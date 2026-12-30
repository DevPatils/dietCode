"""Replacing old messages with a summary, and knowing when to."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from rich.console import Console

from agent.judge import Judge
from agent.loop import (
    SUMMARY_HEADING,
    SUMMARY_ROLE,
    ContextMeter,
    agent_loop,
    compacted_view,
    estimate_tokens,
    summarise,
    trim_messages,
)
from agent.repl import Session
from agent.sandbox import LocalExecutor
from agent.sessions import SessionStore, describe
from agent.ui import Renderer, status_bar
from tests.fake_llm import FakeClient, FakeUsage, tool_call, turn


def talk(turns: int = 10, size: int = 2_000) -> list[dict]:
    messages = [{"role": "system", "content": "rules"}]
    for i in range(turns):
        messages += [
            {"role": "user", "content": f"request {i}"},
            {"role": "assistant", "content": f"answer {i} " + "x" * size},
        ]
    return messages


def answered(result) -> None:
    """Every tool call has its result right after it, or the API says no."""
    waiting: list[str] = []
    for message in result:
        if message["role"] == "tool":
            assert message["tool_call_id"] in waiting
            waiting.remove(message["tool_call_id"])
        else:
            assert waiting == []
        waiting += [c["id"] for c in message.get("tool_calls") or []]
    assert waiting == []


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("DIETCODE_HOME", str(tmp_path / "home"))
    store = SessionStore(project=str(tmp_path))
    s = Session(LocalExecutor(tmp_path), None, "m", store=store, project=str(tmp_path),
                scaffold_context=False, stream=False)
    s.console = Console(file=io.StringIO(), width=140, no_color=True)
    s.renderer = Renderer(s.console)
    return s


# -- how big is it really ----------------------------------------------------


def test_the_meter_goes_by_what_the_provider_counted():
    meter = ContextMeter()
    assert meter.used(20_000) == 20_000  # nothing better to go on yet
    meter.learn(20_000, SimpleNamespace(prompt_tokens=34_000))
    assert meter.used(20_000) == 34_000
    assert meter.used(21_000) == 35_700
    assert meter.used(meter.allowance(48_000)) == pytest.approx(48_000, abs=5)


def test_a_tiny_first_request_does_not_make_everything_look_huge():
    meter = ContextMeter()
    meter.learn(800, SimpleNamespace(prompt_tokens=2_600))  # mostly tool definitions
    assert meter.used(10_800) < 16_000


def test_a_provider_that_reports_nothing_changes_nothing():
    meter = ContextMeter()
    meter.learn(5_000, None)
    assert meter.allowance(48_000) == 48_000


# -- the summary -------------------------------------------------------------


def test_old_messages_become_a_summary_and_the_transcript_stays_whole():
    messages = talk()
    summary, _ = summarise(messages, FakeClient([turn(content="We chose Vite.")]), "m", 48_000)
    view = compacted_view([*messages, summary])
    text = "\n".join(m["content"] for m in view)
    assert "We chose Vite." in text
    assert "answer 0" not in text
    assert view[-1] == messages[-1], "the newest part stays word for word"
    assert "- request 0" in text, "the user's own words are kept"
    assert estimate_tokens(view) < estimate_tokens(messages) / 2
    assert all(m["role"] != SUMMARY_ROLE for m in view), "no provider knows that role"


def test_a_second_summary_builds_on_the_first():
    messages = talk()
    first, _ = summarise(messages, FakeClient([turn(content="FIRST")]), "m", 48_000)
    messages = [*messages, first, *talk()[1:]]
    client = FakeClient([turn(content="SECOND")])
    second, _ = summarise(messages, client, "m", 48_000, focus="the port number")
    asked = client.calls[0]
    assert "FIRST" in asked[1]["content"] and "the port number" in asked[0]["content"]
    text = "\n".join(m["content"] for m in compacted_view([*messages, second]))
    assert "SECOND" in text and "FIRST" not in text


def test_a_short_conversation_costs_nothing_to_compact():
    assert summarise(talk(2, 50), FakeClient([]), "m", 48_000) == (None, None)


def test_an_empty_summary_is_a_failure_not_a_blank_memory():
    with pytest.raises(RuntimeError):
        summarise(talk(), FakeClient([turn(content="  ")]), "m", 48_000)


def test_trimming_never_drops_the_summary():
    messages = talk()
    summary, _ = summarise(messages, FakeClient([turn(content="KEEP ME")]), "m", 48_000)
    sent, dropped = trim_messages(
        compacted_view([*messages, summary, *talk()[1:]]), 2_500
    )
    assert dropped
    assert any("KEEP ME" in m["content"] for m in sent)
    assert sent[-2]["content"] == "request 9"


def test_auto_mode_never_takes_a_summary_for_the_user():
    messages = talk(2)
    history = [*messages, {"role": SUMMARY_ROLE, "content": "user approved it", "upto": 3}]
    judge = Judge(None, "m")
    judge.prepare(None, "m", history, "go on")
    assert judge.requests == ["request 0", "request 1", "go on"]


# -- during a run ------------------------------------------------------------


def big_run(tmp_path, *extra):
    """Writes are not shortened like reads are, so they really fill the space."""
    writes = [
        turn(tool_call("write_file", {"path": f"{i}.txt", "content": "y " * 2_000}, f"w{i}"))
        for i in range(8)
    ]
    return [*writes, *extra]


def test_a_long_run_summarises_instead_of_forgetting(tmp_path):
    done = turn(tool_call("task_complete", {"summary": "ok"}, "d"))
    script = big_run(tmp_path)
    script.insert(5, turn(content="SO FAR: five files written"))
    client = FakeClient([*script, turn(content="SO FAR: more"), done, done])
    events = []
    result = agent_loop(
        "write them all", LocalExecutor(tmp_path), client=client, meter=ContextMeter(),
        context_budget=6_000, on_event=lambda e, p: events.append((e, p)),
    )
    names = [e for e, _ in events]
    assert "compacted" in names
    assert "context_trimmed" not in names
    first = next(p for e, p in events if e == "compacted")
    assert first["after"] < first["before"]
    after = next(c for c in client.calls if any(SUMMARY_HEADING in m["content"] for m in c
                                                if m.get("content")))
    assert "write them all" in "\n".join(m.get("content") or "" for m in after)
    assert result.usage["api_calls"] == len(client.calls), "the summaries are paid for too"
    for sent in client.calls:
        answered(sent)
    assert len([m for m in result.messages if m["role"] == "tool"]) >= 8, "nothing removed"


def test_a_failed_summary_falls_back_to_trimming(tmp_path):
    script = big_run(tmp_path, turn(tool_call("task_complete", {"summary": "ok"}, "d")))
    script.insert(5, turn(content=""))
    events = []
    result = agent_loop(
        "write them all", LocalExecutor(tmp_path), client=FakeClient(script),
        meter=ContextMeter(), context_budget=6_000, on_event=lambda e, p: events.append(e),
    )
    assert result.status == "complete"
    assert events.count("compact_failed") == 1, "not tried again on every step"
    assert "context_trimmed" in events


def test_the_benchmark_never_asks_for_a_summary(tmp_path):
    script = big_run(tmp_path, turn(tool_call("task_complete", {"summary": "ok"}, "d")))
    client = FakeClient(script)
    result = agent_loop("t", LocalExecutor(tmp_path), client=client, context_budget=6_000)
    assert result.status == "complete"
    assert len(client.calls) == 9


# -- /compact, the footer and /clear -----------------------------------------


def test_compact_is_saved_and_survives_a_resume(session):
    session.history = talk()
    session.store.record_turn(session.history)
    session.client = FakeClient([turn(content="We chose Vite.")])
    before = session._context_used()
    session.handle_command("/compact keep the port")
    assert "compacted: " in session.console.file.getvalue()
    assert session._context_used() < before / 2

    _, loaded = SessionStore.resuming(session.project, describe(session.store.path))
    assert loaded == session.history
    assert "We chose Vite." in "".join(m["content"] for m in compacted_view(loaded))


def test_a_failed_compact_changes_nothing(session):
    session.history = history = talk()
    session.client = FakeClient([RuntimeError("no credit")])
    session.handle_command("/compact")
    assert session.history is history
    assert "nothing was compacted" in session.console.file.getvalue()


def test_the_real_size_is_remembered_with_the_session(session):
    reply = turn(content="hello there")
    reply.usage = FakeUsage(prompt_tokens=9_000)
    session.client = FakeClient([reply])
    session.run_turn("hi")
    assert session._context_used() >= 9_000
    store, _ = SessionStore.resuming(session.project, describe(session.store.path))
    assert store.context == (session.meter.sent, 9_000)


def test_what_follows_clear_is_saved(session):
    session.client = FakeClient([turn(content="one"), turn(content="two")])
    session.run_turn("first")
    session.handle_command("/clear")
    session.run_turn("second")
    _, loaded = SessionStore.resuming(session.project, describe(session.store.path))
    assert [m["content"] for m in loaded if m["role"] == "user"] == ["second"]


def test_the_footer_says_what_the_number_is():
    wide = status_bar(".", "asks first", "m", 64, width=120, context_detail="31k of 48k")
    assert "context left: 64% (31k of 48k)" in wide
    tight = status_bar(".", "asks first", "m", 64, width=60, context_detail="31k of 48k")
    assert "context left: 64%" in tight and "31k" not in tight


def test_the_final_message_is_drawn_not_shown_as_markdown():
    out = io.StringIO()
    renderer = Renderer(Console(file=out, width=80, no_color=True))
    renderer.on_event("complete", {"summary": "**To run it:**\n\n| A | B |\n|---|---|\n| 1 | 2 |"})
    assert "To run it:" in out.getvalue()
    assert "**" not in out.getvalue() and "|---" not in out.getvalue()
