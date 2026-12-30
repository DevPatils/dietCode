"""Prompt caching: asked for on every provider, and not broken by our own trimming."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.loop import ContextMeter, Usage, estimate_tokens, shrink_tool_results
from agent.providers import make_transport
from agent.providers._openai_shape import usage_from
from agent.providers.anthropic_api import _from_message
from agent.providers.caching import mark_messages
from agent.providers.gemini_api import _usage
from agent.tools import TOOLS
from agent.ui import cached_note


def call(n: int, name: str = "read_file") -> dict:
    function = {"name": name, "arguments": json.dumps({"path": f"f{n}.py"})}
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{n}", "type": "function", "function": function}]}


def answer(n: int, text: str = "contents") -> dict:
    return {"role": "tool", "tool_call_id": f"c{n}", "content": text}


HISTORY = [
    {"role": "system", "content": "rules"},
    {"role": "user", "content": "do it"},
    call(1), answer(1), call(2), answer(2),
]


def marked(messages) -> list[int]:
    return [
        i for i, m in enumerate(messages)
        if isinstance(m["content"], list) and "cache_control" in m["content"][-1]
    ]


class Rejected(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status_code = status


def capture(monkeypatch, transport, errors=()):
    """Every request the transport makes; the first ones fail with `errors`."""
    sent, errors = [], list(errors)

    def create(**kwargs):
        sent.append(kwargs)
        if errors:
            raise errors.pop(0)
        message = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    monkeypatch.setattr(transport._client.chat.completions, "create", create)
    return sent


def test_marks_the_system_prompt_and_the_last_two_turns():
    assert marked(mark_messages(HISTORY)) == [0, 3, 5]
    assert marked(HISTORY) == [], "the caller's messages are the transcript"


def test_results_answering_one_turn_count_once():
    batch = [*HISTORY[:4], call(2), answer(2), answer(3), answer(4)]
    assert marked(mark_messages(batch)) == [0, 3, 7]


def test_claude_is_asked_to_save_tools_system_and_conversation(monkeypatch):
    transport = make_transport("anthropic", "k")
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(content=[], usage=None)

    monkeypatch.setattr(transport._client.messages, "create", create)
    transport.complete(model="claude-x", messages=HISTORY, tools=TOOLS)
    transport.complete(model="claude-x", messages=HISTORY, tools=[])

    assert sent[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert marked(sent[0]["messages"]) == [2, 4]
    assert "cache_control" not in json.dumps(sent[1], default=str), "asked once: never read back"


def test_claude_prompt_tokens_cover_the_whole_request():
    """input_tokens leaves the cached part out; the context meter would think the
    conversation had shrunk to nothing."""
    raw = SimpleNamespace(
        input_tokens=5, output_tokens=7, cache_read_input_tokens=900, cache_creation_input_tokens=95
    )
    usage = _from_message(SimpleNamespace(content=[], usage=raw)).usage
    assert (usage.prompt_tokens, usage.total_tokens) == (1_000, 1_007)
    assert (usage.cached_tokens, usage.cache_write_tokens) == (900, 95)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"prompt_tokens_details": SimpleNamespace(cached_tokens=80)}, (80, 0)),
        ({"prompt_tokens_details": {"cached_tokens": 80, "cache_write_tokens": 9}}, (80, 9)),
        ({"prompt_cache_hit_tokens": 64}, (64, 0)),
        ({"cache_creation_input_tokens": 12, "prompt_tokens_details": None}, (0, 12)),
        ({}, (0, 0)),
    ],
)
def test_cached_tokens_are_read_however_a_service_names_them(raw, expected):
    usage = usage_from(SimpleNamespace(prompt_tokens=100, total_tokens=110, **raw))
    assert (usage.cached_tokens, usage.cache_write_tokens) == expected
    assert usage.prompt_tokens == 100


def test_gemini_cached_tokens():
    assert _usage(SimpleNamespace(prompt_token_count=50, cached_content_token_count=40)).cached_tokens == 40


@pytest.mark.parametrize(
    ("provider", "address", "model", "keyed", "marks"),
    [
        ("openai", None, "gpt-5", True, []),
        ("other", "https://openrouter.ai/api/v1", "anthropic/claude-x", True, [0, 3, 5]),
        ("other", "https://openrouter.ai/api/v1", "qwen/qwen3-max", True, [0, 3, 5]),
        ("other", "https://api.x.ai/v1", "grok-4", True, []),
        ("other", "https://api.mistral.ai/v1", "mistral-large-latest", True, []),
        ("other", "https://api.deepseek.com", "deepseek-chat", False, []),
        ("other", "http://localhost:11434/v1", "llama3", False, []),
    ],
)
def test_each_service_is_asked_its_own_way(monkeypatch, provider, address, model, keyed, marks):
    transport = make_transport(provider, "k", base_url=address)
    sent = capture(monkeypatch, transport)
    for _ in range(2):
        transport.complete(model=model, messages=HISTORY, tools=TOOLS)
    keys = [(s.get("extra_body") or {}).get("prompt_cache_key") for s in sent]
    assert bool(keys[0]) is keyed and keys[0] == keys[1]
    assert marked(sent[0]["messages"]) == marks


def test_vercel_marks_claude_and_leaves_the_rest_to_the_gateway(monkeypatch):
    transport = make_transport("vercel", "k")
    sent = capture(monkeypatch, transport)
    transport.complete(model="anthropic/claude-x", messages=HISTORY, tools=TOOLS)
    transport.complete(model="google/gemini-x", messages=HISTORY, tools=TOOLS)
    assert marked(sent[0]["messages"]) == [0, 3, 5]
    assert "extra_body" not in sent[0]
    assert sent[1]["extra_body"]["providerOptions"]["gateway"]["caching"] == "auto"
    assert marked(sent[1]["messages"]) == []
    assert sent[0]["extra_headers"] == sent[1]["extra_headers"]


def test_a_service_that_refuses_the_fields_still_answers(monkeypatch):
    transport = make_transport("other", "k", base_url="https://api.x.ai/v1")
    sent = capture(monkeypatch, transport, [Rejected("unknown field prompt_cache_key")])
    for _ in range(2):
        assert transport.complete(model="grok", messages=HISTORY, tools=TOOLS).content == "ok"
    assert ["extra_body" in s for s in sent] == [True, False, False], "asked once, then not again"


def test_an_unrelated_refusal_is_reported_and_caching_stays_on(monkeypatch):
    transport = make_transport("openai", "k")
    bad = [Rejected("prompt is too long"), Rejected("prompt is too long")]
    sent = capture(monkeypatch, transport, bad)
    with pytest.raises(Rejected, match="too long"):
        transport.complete(model="gpt", messages=HISTORY, tools=TOOLS)
    transport.complete(model="gpt", messages=HISTORY, tools=TOOLS)
    assert "extra_body" in sent[-1]


def test_a_bad_key_is_not_tried_twice(monkeypatch):
    transport = make_transport("openai", "k")
    sent = capture(monkeypatch, transport, [Rejected("bad key", 401)])
    with pytest.raises(Rejected):
        transport.complete(model="gpt", messages=HISTORY, tools=TOOLS)
    assert len(sent) == 1


def growing(steps: int, budget: int, already) -> int:
    """How many steps changed something the previous request had already sent."""
    messages, before, broken = HISTORY[:2], [], 0
    for n in range(steps):
        messages = [*messages, call(n), answer(n, f"{n} " + "x" * 2_000)]
        view = shrink_tool_results(messages, budget, already)
        assert estimate_tokens(view) <= budget
        broken += view[: len(before)] != before
        before = view
    return broken


def test_a_full_conversation_is_shortened_rarely_not_every_step():
    assert growing(30, 6_000, None) > 15, "what it did: the cache lost on nearly every step"
    assert growing(30, 6_000, set()) <= 6


def test_showing_the_context_left_does_not_shorten_anything():
    from agent.loop import context_in_use

    meter = ContextMeter()
    messages = [*HISTORY[:2]]
    for n in range(20):
        messages += [call(n), answer(n, "x" * 2_000)]
    context_in_use(messages, meter, 5_000)
    assert meter.shrunk == set()


def test_usage_adds_up_and_is_shown():
    usage = Usage()
    for _ in range(2):
        usage.add(SimpleNamespace(prompt_tokens=10, cached_tokens=8, cache_write_tokens=1))
    assert (usage.as_dict()["cached_tokens"], usage.as_dict()["cache_write_tokens"]) == (16, 2)
    assert cached_note(52_000) == " (52,000 cached)"
    assert cached_note(0) == ""
