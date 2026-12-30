"""The context limit follows the model."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from agent import auth, models
from agent.models import UNKNOWN_BUDGET, budget_for, context_budget
from agent.providers import make_transport


class Provider:
    def __init__(self, window):
        self.window, self.asked = window, 0

    def context_window(self, _model):
        self.asked += 1
        if isinstance(self.window, Exception):
            raise self.window
        return self.window


@pytest.mark.parametrize(
    ("window", "model", "expected"),
    [
        (1_000_000, "claude-sonnet-5-6", 150_000),
        (1_000_000, "anthropic/claude-haiku-5.5", 100_000),
        (1_000_000, "claude-haiku-5-5", 100_000),
        (131_072, "openai/gpt-oss-120b", 91_750),
        (32_768, "small", 22_937),
        (None, "mystery", UNKNOWN_BUDGET),
    ],
)
def test_the_limit_for_a_model(window, model, expected):
    assert budget_for(window, model) == expected


def test_it_is_asked_once_and_remembered():
    provider = Provider(131_072)
    for _ in range(3):
        assert context_budget(provider, "groq", "m") == 91_750
    assert provider.asked == 1
    context_budget(provider, "groq", "another")
    assert provider.asked == 2


def test_a_failure_is_not_remembered():
    provider = Provider(RuntimeError("offline"))
    assert context_budget(provider, "groq", "m") == UNKNOWN_BUDGET
    provider.window = 131_072
    assert context_budget(provider, "groq", "m") == 91_750


def test_an_address_given_for_one_run_is_never_remembered():
    provider = Provider(32_768)
    context_budget(provider, "openai", "gpt-5", remember=False)
    assert not (auth.CONFIG_DIR / "model-sizes.json").exists()
    provider.window = None
    assert context_budget(provider, "openai", "gpt-5", remember=False) == UNKNOWN_BUDGET


@pytest.mark.parametrize(("model", "expected"), [("gpt-4o-mini", 89_600), ("gpt-5.4", 150_000), ("o9", UNKNOWN_BUDGET)])
def test_openai_does_not_say_so_we_do(model, expected):
    assert context_budget(Provider(None), "openai", model) == expected


def test_a_slow_provider_does_not_hold_up_the_start(monkeypatch):
    monkeypatch.setattr(models, "LOOKUP_SECONDS", 0.1)
    slow = SimpleNamespace(context_window=lambda _m: time.sleep(3))
    started = time.monotonic()
    assert context_budget(slow, "groq", "m") == UNKNOWN_BUDGET
    assert time.monotonic() - started < 1


def test_a_damaged_file_is_ignored():
    auth.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for text in ("{", "[]", '{"x": 1}'):
        (auth.CONFIG_DIR / "model-sizes.json").write_text(text)
        assert context_budget(Provider(131_072), "groq", "m") == 91_750


@pytest.mark.parametrize("name", ["context_window", "context_length", "max_context_length", "max_model_len"])
@pytest.mark.parametrize("provider", ["groq", "openai", "vercel"])
def test_whatever_a_service_calls_it(monkeypatch, provider, name):
    transport = make_transport(provider, "k")
    listed = [SimpleNamespace(id="other", **{name: 5}), SimpleNamespace(id="m", **{name: 64_000})]
    monkeypatch.setattr(transport._client.models, "list", lambda: SimpleNamespace(data=listed))
    assert transport.context_window("m") == 64_000
    assert transport.context_window("missing") is None


def test_anthropic_and_gemini_are_asked_about_the_one_model(monkeypatch):
    claude = make_transport("anthropic", "k")
    monkeypatch.setattr(claude._client.models, "retrieve", lambda _m: SimpleNamespace(max_input_tokens=7))
    assert claude.context_window("m") == 7
    gemini = make_transport("gemini", "k")
    monkeypatch.setattr(type(gemini._client.models), "get", lambda _s, model: SimpleNamespace(input_token_limit=9))
    assert gemini.context_window("m") == 9


def test_switching_model_resizes_unless_the_user_chose(monkeypatch):
    from agent.repl import Session

    for fixed, expected in ((False, 91_750), (True, 20_000)):
        session = Session(SimpleNamespace(), Provider(131_072), "a", provider="groq",
                          context_budget=20_000, fixed_budget=fixed)
        session.meter.ceiling = 4_000
        assert session.context_budget == 4_000, "a small plan wins over any setting"
        session._set_model("b")
        assert session.context_budget == expected
