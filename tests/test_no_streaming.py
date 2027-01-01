"""Models that take tools only when the reply is not streamed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.loop import agent_loop
from agent.providers import make_transport
from agent.sandbox import LocalExecutor
from agent.tools import TOOLS
from agent.ui import humanize_error
from tests.test_caching import Rejected

# As it came back for deepseek/deepseek-r1.
REFUSAL = (
    "Error code: 400 - {'error': {'message': \"This model doesn't support tool use in "
    "streaming mode.\", 'type': 'AI_APICallError'}}"
)
NO_TOOLS = "Error code: 400 - {'error': {'message': \"This model doesn't support tool use.\"}}"
ASK = [{"role": "user", "content": "hi"}]


def service(monkeypatch, transport, whole_reply=None):
    """Refuses to stream with tools. Returns the `stream` of every request made."""
    asked = []

    def create(**kwargs):
        asked.append(bool(kwargs.get("stream")))
        if kwargs.get("stream"):
            raise Rejected(REFUSAL)
        if isinstance(whole_reply, Exception):
            raise whole_reply
        message = SimpleNamespace(content="It is a CLI agent.", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    monkeypatch.setattr(transport._client.chat.completions, "create", create)
    return asked


@pytest.fixture(params=["vercel", "openai"])
def transport(request):
    return make_transport(request.param, "k")


def test_it_asks_again_without_streaming_and_remembers(monkeypatch, transport):
    asked, shown = service(monkeypatch, transport), []
    for _ in range(2):
        done = transport.complete(
            model="deepseek/deepseek-r1", messages=ASK, tools=TOOLS, stream=True,
            on_text=shown.append,
        )
        assert done.content == "It is a CLI agent."
    assert asked == [True, False, False], "refused once, then not tried again"
    assert shown == ["It is a CLI agent."] * 2
    assert transport._ask_for_caching, "caching was not what it refused"


def test_only_that_model_stops_streaming(monkeypatch, transport):
    asked = service(monkeypatch, transport)
    for model in ("deepseek/deepseek-r1", "other/model"):
        transport.complete(model=model, messages=ASK, tools=TOOLS, stream=True)
    assert asked == [True, False, True, False]


def test_the_user_sees_the_reply(monkeypatch, tmp_path):
    transport, events = make_transport("vercel", "k"), []
    service(monkeypatch, transport)
    result = agent_loop(
        "what is this?", LocalExecutor(tmp_path), client=transport, stream=True,
        model="deepseek/deepseek-r1", on_event=lambda name, p: events.append((name, p.get("text"))),
    )
    assert result.status == "stopped"
    assert ("assistant_delta", "It is a CLI agent.") in events


def test_a_model_with_no_tools_at_all_says_so(monkeypatch, transport):
    service(monkeypatch, transport, whole_reply=Rejected(NO_TOOLS))
    with pytest.raises(Rejected) as failed:
        transport.complete(model="m", messages=ASK, tools=TOOLS, stream=True)
    headline, hint = humanize_error(str(failed.value), "vercel")
    assert headline == "this model cannot use tools" and "/model" in hint
