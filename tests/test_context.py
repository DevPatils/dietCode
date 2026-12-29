"""What the model is shown over a long run, and what stops a run.

The two belong together: a higher step limit is only safe if step 40 still
knows what step 1 was asked to do.
"""

from __future__ import annotations

import json
import os

import pytest

import agent.repl as repl
from agent.loop import (
    DEFAULT_CONTEXT_BUDGET,
    DEFAULT_MAX_ITERATIONS,
    ENVIRONMENT_HEADING,
    STUCK_STOP_AT,
    STUCK_WARN_AT,
    SYSTEM_PROMPT,
    agent_loop,
    estimate_tokens,
    trim_messages,
    with_environment,
)
from agent.permissions import PermissionGate, deny_all
from agent.sandbox import DockerExecutor, LocalExecutor
from agent.snapshots import SnapshotStore, Snapshotting
from agent.tools import MAX_TOOL_RESULT_CHARS, execute_tool
from tests.fake_llm import FakeClient, tool_call, turn

TASK = "Add rate limiting. Do NOT change public signatures. Limit is 100/min per user."


@pytest.fixture
def executor(tmp_path):
    return LocalExecutor(tmp_path)


def call_message(name, args, *ids):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": i,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for i in ids
        ],
    }


def answer(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def assert_valid(sent):
    """Every call answered by the results right behind it, and none orphaned."""
    open_ids: list[str] = []
    for message in sent:
        if message["role"] == "tool":
            assert message["tool_call_id"] in open_ids
            open_ids.remove(message["tool_call_id"])
        else:
            assert not open_ids, "a tool call went unanswered"
            open_ids = [c["id"] for c in message.get("tool_calls", [])]
    assert not open_ids


# -- the request survives ---------------------------------------------------


@pytest.mark.parametrize("reads", [1, 2, 3])
@pytest.mark.parametrize("budget", [DEFAULT_CONTEXT_BUDGET, 6_000])
def test_every_request_of_a_40_step_run_contains_the_task(executor, tmp_path, reads, budget):
    """The bug: at two large reads a step the task was gone by request 13."""
    script = []
    for step in range(39):
        calls = []
        for n in range(reads):
            name = f"f{step}_{n}.txt"
            (tmp_path / name).write_text("x" * 7_900, encoding="utf-8")
            calls.append(tool_call("read_file", {"path": name}, f"c{step}_{n}"))
        script.append(turn(*calls))
    script.append(turn(tool_call("task_complete", {"summary": "done"})))
    client = FakeClient(script)

    result = agent_loop(
        TASK, executor, client=client, context_budget=budget, max_iterations=40
    )

    assert result.status == "complete"
    assert len(client.calls) == 40
    for sent in client.calls:
        # Its own paragraph, not its own message: the note about dropped
        # messages comes just before it, and some services glue the two.
        asked = "\n\n".join(m["content"] for m in sent if m["role"] == "user")
        assert asked.split("\n\n").count(TASK) == 1
        assert_valid(sent)


def test_at_the_default_budget_every_step_stays_on_record(executor, tmp_path):
    script = []
    for step in range(39):
        (tmp_path / f"f{step}.txt").write_text("x" * 7_900, encoding="utf-8")
        script.append(turn(tool_call("read_file", {"path": f"f{step}.txt"}, f"c{step}")))
    script.append(turn(tool_call("task_complete", {"summary": "done"})))
    client = FakeClient(script)
    agent_loop(TASK, executor, client=client, max_iterations=40)

    last = json.dumps(client.calls[-1])
    assert all(f"f{step}.txt" in last for step in range(39))
    assert estimate_tokens(client.calls[-1]) <= DEFAULT_CONTEXT_BUDGET * 1.01


def test_rules_from_earlier_messages_outlive_their_turns():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Never touch the database."},
        {"role": "assistant", "content": "y" * 20_000},
        {"role": "user", "content": "Now add caching."},
        call_message("run_shell", {"command": "ls"}, "a"),
        answer("a", "z" * 6_000),
    ]
    sent, dropped = trim_messages(messages, 2_500)
    assert dropped == 2
    assert "Never touch the database." in sent[1]["content"]
    assert sent[2]["content"] == "Now add caching."


# -- shrinking comes before dropping ----------------------------------------


def long_run(steps, name="read_file", size=8_000):
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": TASK}]
    for i in range(steps):
        messages.append(call_message(name, {"path": f"f{i}.py"}, f"c{i}"))
        messages.append(answer(f"c{i}", f"exit_code: {i}\n" + "x" * size + "VERDICT"))
    return messages


def test_old_results_shrink_first_and_recent_ones_stay_whole():
    messages = long_run(10)
    sent, dropped = trim_messages(messages, 12_000)
    assert dropped == 0
    assert len(sent) == len(messages)
    assert "f0.py" in sent[3]["content"] and len(sent[3]["content"]) < 300
    assert [m["content"] for m in sent if m["role"] == "tool"][-4:] == [
        m["content"] for m in messages if m["role"] == "tool"
    ][-4:]


def test_shrinking_does_not_touch_the_callers_transcript():
    messages = long_run(10)
    before = json.dumps(messages)
    trim_messages(messages, 12_000)
    assert json.dumps(messages) == before


def test_a_shrunk_command_keeps_its_exit_code_and_last_lines():
    sent, _ = trim_messages(long_run(10, name="run_shell"), 12_000)
    assert "exit_code: 0" in sent[3]["content"]
    assert sent[3]["content"].endswith("VERDICT")
    assert "again" not in sent[3]["content"], "a command may not be safe to repeat"


def test_a_subagents_summary_is_never_shrunk():
    """It is the only copy: the child's transcript is gone."""
    messages = long_run(10)
    messages[2] = call_message("spawn_subagent", {"task": "survey"}, "c0")
    sent, _ = trim_messages(messages, 14_000)
    assert sent[3]["content"] == messages[3]["content"]


def test_a_large_newest_batch_is_kept_whole():
    messages = long_run(3)
    ids = [f"b{i}" for i in range(7)]
    messages.append(call_message("read_file", {"path": "p"}, *ids))
    messages += [answer(i, "n" * 4_000) for i in ids]
    sent, _ = trim_messages(messages, 8_000)
    assert [m["content"] for m in sent[-7:]] == ["n" * 4_000] * 7


def test_repeated_call_ids_describe_the_right_call():
    """Synthesized ids restart every turn, so call_1_0 can appear twice."""
    messages = [{"role": "user", "content": TASK}]
    for i in range(8):
        messages.append(call_message("read_file", {"path": f"f{i}.py"}, "call_1_0"))
        messages.append(answer("call_1_0", "x" * 8_000))
    sent, _ = trim_messages(messages, 10_000)
    assert "f0.py" in sent[2]["content"]
    assert "f1.py" in sent[4]["content"]


# -- reading part of a file -------------------------------------------------


@pytest.fixture
def big_file(tmp_path):
    lines = [f"line {i} " + "." * 40 for i in range(1, 1_001)]
    (tmp_path / "big.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def test_a_long_file_can_be_read_to_the_end(executor, big_file):
    """Follow the hints and every line turns up exactly once, in order."""
    seen, start = [], 1
    for _ in range(50):
        out = execute_tool("read_file", {"path": "big.py", "start_line": start}, executor)
        assert len(out) < MAX_TOOL_RESULT_CHARS + 200
        body, _, note = out.rpartition("\n\n[Lines ")
        seen += body.split("\n")
        if "Continue with start_line=" not in note:
            break
        start = int(note.split("start_line=")[1].split(".")[0])
    assert seen == big_file


def test_a_long_file_without_a_range_says_how_to_get_the_rest(executor, big_file):
    out = execute_tool("read_file", {"path": "big.py"}, executor)
    assert out.startswith("line 1 ")
    assert "of 1000 in big.py. Continue with start_line=" in out


@pytest.mark.parametrize("start,end", [(500, 502), ("500", "502")])
def test_a_range_returns_exactly_those_lines(executor, big_file, start, end):
    out = execute_tool(
        "read_file", {"path": "big.py", "start_line": start, "end_line": end}, executor
    )
    assert out.split("\n\n[")[0].split("\n") == big_file[499:502]


@pytest.mark.parametrize(
    "args", [{"start_line": 5_000}, {"start_line": 10, "end_line": 5}]
)
def test_an_impossible_range_is_explained(executor, big_file, args):
    assert execute_tool("read_file", {"path": "big.py", **args}, executor).startswith("Error:")


@pytest.mark.parametrize("args", [{"start_line": "junk"}, {"end_line": [1]}, {"start_line": -3}])
def test_a_nonsense_range_still_reads(executor, tmp_path, args):
    (tmp_path / "a.txt").write_text("one\ntwo", encoding="utf-8")
    assert execute_tool("read_file", {"path": "a.txt", **args}, executor) == "one\ntwo"


def test_an_enormous_single_line_is_still_capped(executor, tmp_path):
    (tmp_path / "min.js").write_text("a" * 50_000, encoding="utf-8")
    out = execute_tool("read_file", {"path": "min.js"}, executor)
    assert len(out) < MAX_TOOL_RESULT_CHARS + 200


# -- the prompt matches the machine -----------------------------------------


def test_the_prompt_describes_the_host_through_every_wrapper(tmp_path):
    inner = Snapshotting(LocalExecutor(tmp_path), SnapshotStore(tmp_path, "s", enabled=False))
    gate = PermissionGate(inner, root=tmp_path, approver=deny_all)
    client = FakeClient([turn(tool_call("task_complete", {"summary": "ok"}))])
    agent_loop("t", gate, client=client)

    system = client.calls[0][0]["content"]
    assert "not in a container" in system
    assert str(tmp_path) in system
    assert ("cmd.exe" in system) == (os.name == "nt")
    assert "Linux container" not in SYSTEM_PROMPT


def test_a_container_is_described_as_one():
    ex = DockerExecutor.__new__(DockerExecutor)
    ex.workdir = "/app"
    prompt = with_environment(SYSTEM_PROMPT, ex)
    assert "Linux container" in prompt and "/app" in prompt


def test_a_resumed_session_gets_the_current_environment(executor, tmp_path):
    ex = DockerExecutor.__new__(DockerExecutor)
    ex.workdir = "/workspace"
    history = [
        {"role": "system", "content": with_environment("sys", ex) + "\n\nkeep me"},
        {"role": "user", "content": "old"},
    ]
    client = FakeClient([turn(tool_call("task_complete", {"summary": "ok"}))])
    agent_loop("t", executor, client=client, history=history)

    system = client.calls[0][0]["content"]
    assert system.count(ENVIRONMENT_HEADING) == 1
    assert "/workspace" not in system
    assert str(tmp_path) in system and "keep me" in system


# -- stuck detection --------------------------------------------------------


def same(n):
    return [turn(tool_call("read_file", {"path": "nope.txt"}, f"c{i}")) for i in range(n)]


def test_a_stuck_agent_is_warned_then_stopped(executor):
    events = []
    client = FakeClient(same(40))
    result = agent_loop(
        "t", executor, client=client, on_event=lambda name, _p: events.append(name)
    )
    assert result.status == "stuck" and not result.ok
    assert result.steps == STUCK_STOP_AT < DEFAULT_MAX_ITERATIONS
    results = [m["content"] for m in result.messages if m["role"] == "tool"]
    assert "exact call" not in results[STUCK_WARN_AT - 2]
    assert "exact call" in results[STUCK_WARN_AT - 1]
    assert "repeat_warning" in events and "stuck" in events
    assert_valid(result.messages)


def test_rerunning_tests_between_edits_is_not_stuck(executor):
    script = []
    for i in range(8):
        script.append(turn(tool_call("write_file", {"path": "a.py", "content": str(i)})))
        script.append(turn(tool_call("run_shell", {"command": "exit 1"})))
    script.append(turn(tool_call("task_complete", {"summary": "ok"})))
    assert agent_loop("t", executor, client=FakeClient(script)).status == "complete"


def test_an_edit_that_fails_does_not_reset_the_count(executor, tmp_path):
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    bad = [
        turn(tool_call("edit_file", {"path": "a.py", "old": "zz", "new": "y"}))
        for _ in range(10)
    ]
    assert agent_loop("t", executor, client=FakeClient(bad)).status == "stuck"


def test_duplicates_in_one_batch_are_not_a_loop(executor):
    batch = turn(*[tool_call("run_shell", {"command": "echo x"}, f"c{i}") for i in range(6)])
    done = turn(tool_call("task_complete", {"summary": "ok"}))
    assert agent_loop("t", executor, client=FakeClient([batch, done])).status == "complete"


def test_a_30_step_task_finishes_on_the_default_limit(executor):
    script = [turn(tool_call("run_shell", {"command": f"echo {i}"})) for i in range(29)]
    script.append(turn(tool_call("task_complete", {"summary": "ok"})))
    result = agent_loop("t", executor, client=FakeClient(script))
    assert (result.status, result.steps) == ("complete", 30)


# -- running low, and carrying on -------------------------------------------


def test_the_model_is_warned_before_the_last_steps(executor):
    client = FakeClient(
        [turn(tool_call("run_shell", {"command": f"echo {i}"})) for i in range(10)]
    )
    result = agent_loop("t", executor, client=client, max_iterations=10)
    warned = ["left in this run" in (c[-1].get("content") or "") for c in client.calls]
    assert warned == [False] * 7 + [True] * 3
    assert "left in this run" not in json.dumps(result.messages), "stale next turn"


def test_carrying_on_adds_no_message(executor):
    first = agent_loop(
        TASK,
        executor,
        client=FakeClient([turn(tool_call("run_shell", {"command": "echo 1"}))]),
        max_iterations=1,
    )
    client = FakeClient([turn(tool_call("task_complete", {"summary": "ok"}))])
    agent_loop(None, executor, client=client, history=first.messages)
    assert [m["content"] for m in client.calls[0] if m["role"] == "user"] == [TASK]


def test_carrying_on_from_nothing_is_an_error(executor):
    with pytest.raises(ValueError):
        agent_loop(None, executor, client=FakeClient([]))


@pytest.mark.parametrize("tty,says_yes,requests", [(True, True, 3), (True, False, 2), (False, True, 2)])
def test_a_session_offers_to_keep_going(executor, monkeypatch, tty, says_yes, requests):
    client = FakeClient(
        [
            turn(tool_call("run_shell", {"command": "echo 1"})),
            turn(tool_call("run_shell", {"command": "echo 2"})),
            turn(tool_call("task_complete", {"summary": "ok"})),
        ]
    )
    monkeypatch.setattr(repl, "interactive", lambda: tty)
    monkeypatch.setattr(repl, "confirm", lambda *a, **k: says_yes)
    session = repl.Session(
        executor, client, model="m", max_iterations=2, local=True, stream=False,
        scaffold_context=False,
    )
    session.run_turn(TASK)
    assert len(client.calls) == requests
    assert session.turns == 1


# -- progress notes ---------------------------------------------------------


def noted(call_id, note, **extra):
    return [
        call_message("update_progress", {"note": note, **extra}, call_id),
        answer(call_id, "Noted."),
    ]


def bulky(n, size=20_000):
    """Turns that cannot be shrunk, so trimming has to drop something."""
    out = []
    for _ in range(n):
        out += [{"role": "assistant", "content": "y" * size}]
    return out


def test_notes_survive_the_turns_that_made_them():
    messages = [
        {"role": "user", "content": TASK},
        *noted("a", "mod_01: fixed drain_jetty"),
        *noted("b", "mod_02: nothing wrong"),
        *bulky(3),
    ]
    sent, dropped = trim_messages(messages, 6_000)
    assert dropped
    assert "mod_01: fixed drain_jetty" in sent[0]["content"]
    assert "mod_02: nothing wrong" in sent[0]["content"]
    assert sent[1]["content"] == TASK
    assert_valid(sent)


def test_a_replaced_note_does_not_come_back():
    """The replacement can still be in view while what it replaced is dropped."""
    messages = [
        {"role": "user", "content": TASK},
        *noted("a", "OLD PLAN"),
        *bulky(3),
        *noted("b", "NEW PLAN", replace="true"),
    ]
    sent, dropped = trim_messages(messages, 6_000)
    assert dropped
    text = json.dumps(sent)
    assert "OLD PLAN" not in text and text.count("NEW PLAN") == 1


def test_when_notes_overflow_the_newest_are_kept():
    messages = [{"role": "user", "content": TASK}]
    for i in range(10):
        messages += noted(f"n{i}", f"note-{i} " + "z" * 900)
    sent, _ = trim_messages([*messages, *bulky(3)], 7_000)
    assert "note-9" in sent[0]["content"] and "note-0" not in sent[0]["content"]


@pytest.mark.parametrize("args", ["{broken", {"note": 5}, {"note": "  "}, {}])
def test_a_malformed_note_is_ignored_when_trimming(args):
    call = call_message("update_progress", {}, "a")
    call["tool_calls"][0]["function"]["arguments"] = (
        args if isinstance(args, str) else json.dumps(args)
    )
    messages = [{"role": "user", "content": TASK}, call, answer("a", "Error: x"), *bulky(3)]
    sent, _ = trim_messages(messages, 6_000)
    assert "progress notes" not in sent[0]["content"]


def big_reads(tmp_path, n, note_every=0):
    script = []
    for i in range(n):
        (tmp_path / f"f{i}.txt").write_text("x" * 7_900, encoding="utf-8")
        calls = [tool_call("read_file", {"path": f"f{i}.txt"}, f"c{i}")]
        if note_every and i % note_every == 0:
            calls.insert(0, tool_call("update_progress", {"note": f"read {i}"}, f"n{i}"))
        script.append(turn(*calls))
    return [*script, turn(tool_call("task_complete", {"summary": "ok"}))]


REMINDER = "Older tool results are now being removed"


def test_the_agent_is_reminded_once_results_start_to_go(executor, tmp_path):
    client = FakeClient(big_reads(tmp_path, 10))
    result = agent_loop(TASK, executor, client=client, context_budget=12_000)
    reminded = [REMINDER in (c[-1].get("content") or "") for c in client.calls]
    assert not any(reminded[:5]) and all(reminded[7:])
    assert REMINDER not in json.dumps(result.messages)


def test_an_agent_that_keeps_notes_is_left_alone(executor, tmp_path):
    client = FakeClient(big_reads(tmp_path, 10, note_every=2))
    agent_loop(TASK, executor, client=client, context_budget=12_000)
    assert not any(REMINDER in json.dumps(c) for c in client.calls)


def test_no_reminder_for_a_tool_the_caller_did_not_offer(executor, tmp_path):
    from agent.tools import TOOLS

    tools = [t for t in TOOLS if t["function"]["name"] != "update_progress"]
    client = FakeClient(big_reads(tmp_path, 10))
    agent_loop(TASK, executor, client=client, context_budget=12_000, tools=tools)
    assert not any(REMINDER in json.dumps(c) for c in client.calls)


def test_the_tool_itself(executor):
    assert execute_tool("update_progress", {"note": "x"}, executor) == "Noted."
    assert execute_tool("update_progress", {"note": " "}, executor).startswith("Error:")
    assert execute_tool("update_progress", {}, executor).startswith("Error:")
