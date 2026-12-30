"""Work is kept after every step, through ctrl-c and through being killed."""

from __future__ import annotations

import json

import pytest

from agent.loop import ContextMeter, agent_loop
from agent.sandbox import LocalExecutor
from agent.sessions import SessionStore, describe, load_messages
from tests.fake_llm import FakeClient, tool_call, turn


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("DIETCODE_HOME", str(tmp_path / "home"))


def write(n: int):
    return turn(tool_call("write_file", {"path": f"{n}.txt", "content": str(n)}, call_id=f"c{n}"))


def valid(messages) -> bool:
    """Every call answered, right after it."""
    for i, m in enumerate(messages):
        ids = [c["id"] for c in m.get("tool_calls") or []]
        if ids != [t.get("tool_call_id") for t in messages[i + 1 : i + 1 + len(ids)]]:
            return False
    return True


def store_for(tmp_path) -> SessionStore:
    return SessionStore(project=str(tmp_path))


def resume(tmp_path, store):
    return SessionStore.resuming(str(tmp_path), describe(store.path))


def test_each_step_is_on_disk_before_the_next_begins(tmp_path):
    store, seen = store_for(tmp_path), []

    def progress(messages):
        store.record_turn(messages)
        saved = load_messages(store.path)
        assert saved == messages and valid(saved)
        seen.append(len(saved))

    done = turn(tool_call("task_complete", {"summary": "ok"}))
    result = agent_loop(
        "t", LocalExecutor(tmp_path), client=FakeClient([write(1), write(2), done]),
        on_progress=progress,
    )
    store.record_turn(result.messages, status="complete")
    assert seen == [2, 4, 6]
    assert load_messages(store.path) == result.messages, "and nothing is written twice"


def test_a_deferred_finish_is_saved_as_it_ended_up(tmp_path):
    """Its answer is rewritten after the batch, and a saved line cannot be."""
    store = store_for(tmp_path)
    batch = turn(
        tool_call("write_file", {"path": "a", "content": "1"}, call_id="a"),
        tool_call("task_complete", {"summary": "done"}, call_id="b"),
    )
    done = turn(tool_call("task_complete", {"summary": "done"}, call_id="c"))
    result = agent_loop(
        "t", LocalExecutor(tmp_path), client=FakeClient([batch, done]),
        on_progress=store.record_turn,
    )
    store.record_turn(result.messages)
    assert load_messages(store.path) == result.messages


def test_ctrl_c_during_a_batch_keeps_what_was_done(tmp_path):
    class Stopped(LocalExecutor):
        def run_shell(self, command, timeout=30):
            raise KeyboardInterrupt

    batch = turn(
        tool_call("write_file", {"path": "a", "content": "1"}, call_id="a"),
        tool_call("run_shell", {"command": "x"}, call_id="b"),
        tool_call("run_shell", {"command": "y"}, call_id="c"),
    )
    kept = []
    with pytest.raises(KeyboardInterrupt):
        agent_loop("t", Stopped(tmp_path), client=FakeClient([batch]),
                   on_progress=lambda m: kept.append(list(m)))
    last = kept[-1]
    assert valid(last)
    assert last[3]["content"].startswith("Wrote")
    assert "partly run" in last[4]["content"] and "partly run" in last[5]["content"]
    assert last[-1]["role"] == "assistant" and "stopped me" in last[-1]["content"]


def test_a_session_killed_between_a_call_and_its_answer_can_be_resumed(tmp_path):
    store = store_for(tmp_path)
    store.record_turn([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": i, "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}
            for i in ("a", "b")]},
        {"role": "tool", "tool_call_id": "a", "content": "fine"},
    ])
    with store.path.open("a", encoding="utf-8") as f:
        f.write('{"type": "message", "message": {"role": "to')  # cut off mid-word

    again, messages = resume(tmp_path, store)
    assert valid(messages) and "closed before this finished" in messages[-1]["content"]
    more = [*messages, {"role": "user", "content": "carry on"}]
    again.record_turn(more)
    assert load_messages(store.path) == more, "the torn line did not swallow the next one"


def test_an_ordinary_resume_adds_nothing(tmp_path):
    store = store_for(tmp_path)
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    store.record_turn(messages)
    before = store.path.read_text(encoding="utf-8")
    again, loaded = resume(tmp_path, store)
    again.record_turn(loaded)
    assert store.path.read_text(encoding="utf-8") == before


class TooBig(Exception):
    status_code = 413


def refuses(client, text: str):
    """The client, refusing its first request."""
    create, first = client.chat.completions.create, [TooBig(text)]

    def once(**kwargs):
        if first:
            raise first.pop()
        return create(**kwargs)

    client.chat.completions.create = once
    return client


PLAN = (
    "Request too large for model `x` on tokens per minute (TPM): Limit 8000, "
    "Requested 21034, please reduce your message size and try again."
)


def test_a_small_plan_is_learnt_from_its_refusal(tmp_path):
    client = refuses(FakeClient([turn(tool_call("task_complete", {"summary": "ok"}))]), PLAN)
    meter, events = ContextMeter(), []
    result = agent_loop("t", LocalExecutor(tmp_path), client=client, meter=meter,
                        on_event=lambda e, p: events.append((e, p)))
    assert result.status == "complete"
    assert meter.ceiling == 4_000, "kept for the turns after this one"
    assert ("plan_limit", {"step": 1, "allowed": 8_000, "budget": 4_000}) in events


@pytest.mark.parametrize("text", [
    "tokens per minute (TPM): Limit 8000, Used 7500, Requested 2000",
    "tokens per day (TPD): Limit 100000, Requested 200000",
    "tokens per minute (TPM): Limit 8000, Requested 500",
])
def test_a_busy_minute_or_a_daily_cap_is_not_a_small_plan(text):
    from agent.loop import plan_limit

    assert plan_limit(TooBig(text)) is None


def test_saved_lines_are_whole(tmp_path):
    store = store_for(tmp_path)
    store.record_turn([{"role": "user", "content": "a\nb"}] * 3)
    assert all(json.loads(line) for line in store.path.read_text(encoding="utf-8").splitlines())
