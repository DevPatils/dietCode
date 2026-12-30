"""Paste a key, pick a model, and find both still there next time."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from rich.console import Console

from agent import auth, cli, commands
from agent.cli import build_parser, resolve_model_config
from agent.commands import login
from agent.providers import TransportError, make_transport
from agent.repl import Session
from agent.sandbox import LocalExecutor
from agent.ui import Renderer, humanize_error


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    monkeypatch.setattr(auth, "_keyring", lambda: None)
    monkeypatch.delenv("DIETCODE_PROVIDER", raising=False)
    for spec in auth.PROVIDERS.values():
        monkeypatch.delenv(spec.env_var, raising=False)


@pytest.fixture
def console():
    return Console(file=io.StringIO(), width=120, force_terminal=False, no_color=True)


@pytest.fixture
def session(tmp_path, console):
    s = Session(LocalExecutor(tmp_path), client=None, model="m", provider="groq")
    s.console = console
    s.renderer = Renderer(console)
    return s


@pytest.fixture
def at_a_terminal(monkeypatch):
    """Someone is there to answer. Returns the keys checked, by provider."""
    checked = []
    monkeypatch.setattr(commands, "interactive", lambda: True)
    monkeypatch.setattr(commands, "check_key", lambda p, k: checked.append((p, k)) or True)
    monkeypatch.setattr(commands, "choose_model", lambda *_a: None)
    return checked


# -- whose key is it ---------------------------------------------------------


@pytest.mark.parametrize(
    "key,provider",
    [
        ("gsk_abc", "groq"),
        ("sk-ant-api03-abc", "anthropic"),
        ("sk-proj-abc", "openai"),
        ("AIzaSyabc", "gemini"),
        ("AQ.Ababc", "gemini"),
        ("vck_abc", "vercel"),
        ("  vck_abc\n", "vercel"),
        ("\ufeffvck_abc", "vercel"),
        ("sk-abc", None),  # OpenAI's old format, and several other companies'
        ("sk-or-v1-abc", "other"),
        ("xai-abc", "other"),
        ("hello", None),
        ("", None),
    ],
)
def test_a_key_says_whose_it_is_only_when_that_is_certain(key, provider):
    assert auth.detect_provider(key) == provider


def test_a_pasted_key_needs_no_provider(console, at_a_terminal, monkeypatch):
    monkeypatch.setattr(commands, "ask_secret", lambda _label: "vck_abc")
    monkeypatch.setattr(commands, "choose", lambda *_a, **_k: pytest.fail("asked anyway"))
    assert login(console, None, None) == 0
    assert at_a_terminal == [("vercel", "vck_abc")]
    assert auth.stored_key("vercel") == "vck_abc"
    assert auth.default_provider() == "vercel"


def test_an_unclear_key_is_asked_about_and_sent_nowhere_first(
    console, at_a_terminal, monkeypatch
):
    monkeypatch.setattr(commands, "choose", lambda *_a, **_k: None)
    assert login(console, None, "sk-unclear") == 130
    assert at_a_terminal == [], "the key went to a provider nobody chose"
    monkeypatch.setattr(commands, "choose", lambda *_a, **_k: "openai")
    assert login(console, None, "sk-unclear") == 0
    assert auth.stored_key("openai") == "sk-unclear"


def test_a_key_for_someone_else_is_not_sent_to_the_named_provider(
    console, at_a_terminal, monkeypatch
):
    monkeypatch.setattr(commands, "confirm", lambda *_a, **_k: True)
    assert login(console, "openai", "vck_abc") == 0
    assert at_a_terminal == [("vercel", "vck_abc")]
    assert auth.stored_key("openai") is None


def test_with_nobody_to_ask_a_mismatched_key_is_refused(console, monkeypatch):
    monkeypatch.setattr(commands, "check_key", lambda *_a: pytest.fail("sent anyway"))
    assert login(console, "openai", "vck_abc") == 1
    assert auth.stored_key("openai") is None
    assert "dietcode login vercel" in console.file.getvalue()


def test_a_retyped_key_may_be_for_another_provider(console, at_a_terminal, monkeypatch):
    typed = iter(["gsk_bad", "vck_good"])
    monkeypatch.setattr(commands, "ask_secret", lambda _label: next(typed))
    monkeypatch.setattr(commands, "check_key", lambda _p, key: key == "vck_good")
    assert login(console, None, None) == 0
    assert auth.stored_key("vercel") == "vck_good"
    assert auth.stored_key("groq") is None


# -- a key from any other company --------------------------------------------


@pytest.mark.parametrize(
    "typed,address",
    [
        ("https://api.deepseek.com/v1", "https://api.deepseek.com/v1"),
        (" api.deepseek.com/v1/ ", "https://api.deepseek.com/v1"),
        ("https://x.ai/v1/chat/completions", "https://x.ai/v1"),
        ("http://localhost:11434/v1", "http://localhost:11434/v1"),
        ("", None),
        ("ftp://x.ai", None),
        ("not an address", None),
    ],
)
def test_the_address_people_paste_is_tidied(typed, address):
    assert auth.clean_address(typed) == address


@pytest.fixture
def other_service(monkeypatch, at_a_terminal):
    """Login where the user answers "Another service", an address and a model."""
    sent = []
    monkeypatch.setattr(commands, "check_key", lambda *a: sent.append(a) or True)
    monkeypatch.setattr(commands, "choose", lambda *_a, **_k: "other")
    monkeypatch.setattr(commands, "ask_text", lambda _q: "https://api.deepseek.com/v1")
    monkeypatch.setattr(commands, "choose_model", lambda *_a: "deepseek-chat")
    return sent


def test_any_other_service_works_and_is_remembered(console, other_service):
    assert login(console, None, "sk-deepseek") == 0
    assert other_service == [("other", "sk-deepseek", "https://api.deepseek.com/v1")]
    assert resolve_model_config(build_parser().parse_args([])) == (
        "sk-deepseek",
        "https://api.deepseek.com/v1",
        "deepseek-chat",
    )
    assert auth.get_provider("other").label == "api.deepseek.com"


def test_a_known_service_needs_no_address(console, other_service, monkeypatch):
    monkeypatch.setattr(commands, "ask_text", lambda _q: pytest.fail("asked anyway"))
    assert login(console, None, "sk-or-v1-abc") == 0
    assert other_service == [("other", "sk-or-v1-abc", "https://openrouter.ai/api/v1")]


def test_no_model_means_nothing_is_half_saved(console, other_service, monkeypatch):
    monkeypatch.setattr(commands, "choose_model", lambda *_a: None)
    assert login(console, None, "sk-or-v1-abc") == 1
    assert auth.stored_key("other") is None
    assert auth.get_provider("other").base_url == ""


def test_moving_to_another_address_drops_the_old_model(console, other_service, monkeypatch):
    login(console, None, "sk-deepseek")
    offered = []
    monkeypatch.setattr(commands, "choose_model", lambda *a: offered.append(a[-1]) or "new")
    login(console, None, "sk-or-v1-abc")
    assert offered == [""], "the old service's model was suggested for the new one"
    assert auth.preferred_model("other") == "new"


def test_a_key_is_never_sent_to_openai_for_want_of_an_address():
    with pytest.raises(TransportError):
        make_transport("other", "sk-x")


@pytest.mark.parametrize("width", [30, 60, 80, 100, 160])
@pytest.mark.parametrize("plain", [True, False])
def test_the_welcome_screen_fits_any_window(monkeypatch, width, plain):
    from agent import ui

    monkeypatch.setattr(ui, "_glyphs", ui._ASCII if plain else ui._UNICODE)
    console = Console(file=io.StringIO(), width=width, no_color=True)
    ui.welcome(console)
    text = console.file.getvalue()
    assert "Paste an API key" in text
    assert max(len(line) for line in text.splitlines()) <= width
    if plain:
        text.encode("cp1252")  # or an old Windows console dies printing it


def test_a_refused_key_from_an_unlisted_service_says_where_to_go(console, monkeypatch):
    monkeypatch.setattr(commands, "check_key", lambda *_a: False)
    assert login(console, None, "sk-or-v1-bad") == 1
    assert "the OpenRouter website" in console.file.getvalue()


def test_the_first_message_does_not_assume_a_provider():
    auth.set_default_provider("gemini")  # logged out since
    with pytest.raises(auth.AuthError) as excinfo:
        resolve_model_config(build_parser().parse_args([]))
    assert "any AI provider" in str(excinfo.value)
    assert "Gemini" not in str(excinfo.value) and "Groq" not in str(excinfo.value)


def test_the_first_run_goes_straight_to_the_hidden_key_box(at_a_terminal, monkeypatch, tmp_path):
    # A yes/no came first once; people pasted the key there, visible, and it meant "no".
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *_a, **_k: False)
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(commands, "ask_secret", lambda *_a: "vck_mine")
    started = []

    def stop_here(**kwargs):
        started.append(kwargs["api_key"])
        raise RuntimeError("far enough")

    monkeypatch.setattr(cli, "make_client", stop_here)
    assert cli.main([]) == 2
    assert at_a_terminal == [("vercel", "vck_mine")]
    assert started == ["vck_mine"]


def test_an_empty_key_on_the_first_run_just_quits(at_a_terminal, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *_a, **_k: False)
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(commands, "ask_secret", lambda *_a: "")
    assert cli.main([]) == 2
    assert at_a_terminal == []


# -- the model is picked once and remembered ---------------------------------


def test_the_model_picked_at_login_is_used_next_time(console, at_a_terminal, monkeypatch):
    monkeypatch.setattr(commands, "choose_model", lambda *_a: "openai/gpt-oss-20b")
    login(console, None, "vck_abc")
    key, base_url, model = resolve_model_config(build_parser().parse_args([]))
    assert (key, base_url, model) == (
        "vck_abc",
        "https://ai-gateway.vercel.sh/v1",
        "openai/gpt-oss-20b",
    )


def test_cancelling_the_picker_keeps_the_key_and_the_default(console, at_a_terminal):
    assert login(console, None, "vck_abc") == 0
    assert auth.preferred_model("vercel") == auth.PROVIDERS["vercel"].default_model


def test_an_unchecked_key_is_not_sent_to_list_models(console, monkeypatch):
    monkeypatch.setattr(commands, "interactive", lambda: True)
    monkeypatch.setattr(commands, "choose_model", lambda *_a: pytest.fail("sent it"))
    assert login(console, "openai", "other-service", check=False) == 0


def test_each_provider_remembers_its_own_model(session):
    session.handle_command("/model openai/gpt-oss-20b")
    assert auth.preferred_model("groq") == "openai/gpt-oss-20b"
    assert auth.preferred_model("gemini") == auth.PROVIDERS["gemini"].default_model


def test_model_flag_is_for_one_run_only():
    auth.store_key("groq", "gsk_x")
    auth.set_preferred_model("groq", "saved")
    parse = build_parser().parse_args
    assert resolve_model_config(parse(["--model", "once"]))[2] == "once"
    assert resolve_model_config(parse([]))[2] == "saved"


def test_a_custom_address_neither_uses_nor_changes_the_saved_model(session):
    auth.store_key("groq", "gsk_x")
    auth.set_preferred_model("groq", "saved")
    args = build_parser().parse_args(["--base-url", "http://localhost:1/v1"])
    assert resolve_model_config(args)[2] != "saved"
    session.remember_model = False
    session.handle_command("/model local-llama")
    assert session.model == "local-llama"
    assert auth.preferred_model("groq") == "saved"


def test_switching_provider_brings_back_its_model_and_sticks(session):
    auth.store_key("vercel", "vck_x")
    auth.store_key("groq", "gsk_x")
    auth.set_preferred_model("vercel", "openai/gpt-oss-20b")
    session.handle_command("/provider vercel")
    assert (session.provider, session.model) == ("vercel", "openai/gpt-oss-20b")
    assert auth.default_provider() == "vercel", "the next run opens on it"


def test_choosing_a_provider_with_no_key_goes_straight_to_login(session, monkeypatch):
    asked = []
    monkeypatch.setattr("agent.repl.interactive", lambda: True)
    monkeypatch.setattr("agent.repl.login", lambda _c, name, _k: asked.append(name) or 1)
    session.handle_command("/provider vercel")
    assert asked == ["vercel"]
    assert session.provider == "groq", "cancelled, so nothing moved"


def test_logging_out_moves_the_model_along_with_the_provider(session):
    auth.store_key("vercel", "vck_x")
    auth.store_key("groq", "gsk_x")
    session.handle_command("/provider vercel")
    session.handle_command("/logout vercel")
    assert session.provider == "groq"
    assert session.model == auth.PROVIDERS["groq"].default_model


def test_settings_that_cannot_be_saved_do_not_end_the_session(session, monkeypatch, tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    monkeypatch.setattr(auth, "CONFIG_DIR", blocker / "under-a-file")
    monkeypatch.setattr(auth, "CONFIG_FILE", blocker / "under-a-file" / "config.json")
    session.handle_command("/model anything")
    assert session.model == "anything"


# -- the gateway -------------------------------------------------------------


def test_only_models_that_can_do_the_job_are_offered():
    def entry(model_id, **extra):
        return SimpleNamespace(id=model_id, **extra)

    transport = make_transport("vercel", "vck_x")
    listing = [
        entry("a/chat", type="language", tags=["tool-use"]),
        entry("a/chat-batch", type="language", tags=["tool-use"]),
        entry("a/no-tools", type="language", tags=["vision"]),
        entry("a/film", type="video", tags=["tool-use"]),
        entry("a/untagged"),
    ]
    transport._client = SimpleNamespace(
        models=SimpleNamespace(list=lambda: SimpleNamespace(data=listing))
    )
    assert transport.list_models() == ["a/chat", "a/untagged"]


def test_requests_go_to_the_gateway():
    from agent.loop import make_client

    client = make_client(
        "vck_x", base_url=auth.PROVIDERS["vercel"].base_url, provider="vercel"
    )
    assert client._client.base_url.host == "ai-gateway.vercel.sh"
    assert client.provider == "vercel"


def test_messages_after_a_failed_turn_are_not_glued_together():
    from agent.loop import join_user_messages

    history = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "a project named mytodo"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "bye"},
    ]
    joined = join_user_messages(history)
    assert [m["content"] for m in joined] == ["s", "a project named mytodo\n\nhello", "hi", "bye"]
    assert history[1]["content"] == "a project named mytodo", "the transcript was edited"


def test_running_out_of_credit_says_what_to_do():
    headline, hint = humanize_error("Error code: 402 - insufficient funds", "vercel")
    assert "credit" in headline and "/provider" in hint
