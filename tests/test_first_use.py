"""The first few minutes: logging in, reading an edit, answering the prompt."""

from __future__ import annotations

import io

import pytest
from rich.console import Console

from agent import auth, commands
from agent.commands import check_key, login
from agent.permissions import Decision, PermissionGate, Request, Risk, command_programs
from agent.sandbox import LocalExecutor
from agent.ui import Renderer, describe_change, describe_tool_call, humanize_error, make_approver


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    home = tmp_path / "home"
    monkeypatch.setattr(auth, "CONFIG_DIR", home)
    monkeypatch.setattr(auth, "CREDENTIALS_FILE", home / "credentials.json")
    monkeypatch.setattr(auth, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(auth, "_keyring", lambda: None)
    monkeypatch.delenv("DIETCODE_PROVIDER", raising=False)
    for spec in auth.PROVIDERS.values():
        monkeypatch.delenv(spec.env_var, raising=False)


@pytest.fixture
def console():
    return Console(file=io.StringIO(), width=120, force_terminal=False, no_color=True)


def output(console: Console) -> str:
    return console.file.getvalue()


# -- checking a key ----------------------------------------------------------


class ApiError(Exception):
    def __init__(self, message, **attrs):
        super().__init__(message)
        self.__dict__.update(attrs)


@pytest.mark.parametrize(
    "error,expected",
    [
        (None, True),
        (ApiError("Invalid API Key", status_code=401), False),
        (ApiError("API key not valid. Please pass a valid API key.", code=400), False),
        (ApiError("Incorrect API key provided", status_code=400), False),
        (ApiError("missing scopes: api.model.read", status_code=401), None),
        (ApiError("forbidden", status_code=403), None),
        (ApiError("bad request", code=400), None),
        (ApiError("overloaded", status_code=503), None),
        (ConnectionError("no route to host"), None),
    ],
)
def test_only_a_clear_refusal_counts_as_one(monkeypatch, error, expected):
    class Fake:
        def check_key(self):
            if error:
                raise error

    monkeypatch.setattr(commands, "make_transport", lambda *_a, **_k: Fake())
    assert check_key("groq", "k") is expected


@pytest.mark.parametrize("provider", list(auth.PROVIDERS))
def test_every_transport_can_check_a_key(provider):
    """The network is blocked here, so a real call has to end in "don't know"."""
    assert check_key(provider, "some-key") is None


def test_a_rejected_key_is_not_saved(console, monkeypatch):
    monkeypatch.setattr(commands, "check_key", lambda *_a: False)
    assert login(console, "groq", "gsk_wrong") == 1
    assert auth.stored_key("groq") is None
    assert "rejected this key" in output(console)


def test_a_typed_key_can_be_typed_again(console, monkeypatch):
    typed = iter(["gsk_wrong", "gsk_right"])
    monkeypatch.setattr(commands, "interactive", lambda: True)
    monkeypatch.setattr(commands, "ask_secret", lambda _label: next(typed))
    monkeypatch.setattr(commands, "check_key", lambda _p, key: key == "gsk_right")
    assert login(console, "groq", None) == 0
    assert auth.stored_key("groq") == "gsk_right"


def test_retries_run_out(console, monkeypatch):
    asked = []
    monkeypatch.setattr(commands, "interactive", lambda: True)
    monkeypatch.setattr(commands, "ask_secret", lambda label: asked.append(label) or "gsk_no")
    monkeypatch.setattr(commands, "check_key", lambda *_a: False)
    assert login(console, "groq", None) == 1
    assert len(asked) == commands.MAX_KEY_ATTEMPTS


def test_offline_still_saves_but_says_so(console, monkeypatch):
    monkeypatch.setattr(commands, "check_key", lambda *_a: None)
    assert login(console, "groq", "gsk_maybe") == 0
    assert auth.stored_key("groq") == "gsk_maybe"
    assert "could not check it" in output(console)


def test_no_check_skips_the_provider(console, monkeypatch):
    monkeypatch.setattr(commands, "check_key", lambda *_a: pytest.fail("asked anyway"))
    assert login(console, "openai", "vck_gateway", check=False) == 0
    assert auth.stored_key("openai") == "vck_gateway"


def test_login_says_when_an_env_var_will_win(console, monkeypatch):
    monkeypatch.setattr(commands, "check_key", lambda *_a: True)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_other")
    login(console, "groq", "gsk_new")
    assert "$GROQ_API_KEY is also set" in output(console)


# -- a rejected key later on -------------------------------------------------


def test_key_advice_names_the_provider_for_a_saved_login():
    auth.store_key("anthropic", "sk-ant-x")
    _, hint = humanize_error("Error code: 401 - invalid x-api-key", "anthropic")
    assert "dietcode login anthropic" in hint and "GROQ" not in hint


def test_key_advice_points_at_the_env_var_when_that_is_the_source(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    _, hint = humanize_error("Error code: 401 - authentication", "openai")
    assert "$OPENAI_API_KEY" in hint and "dietcode login" not in hint


# -- seeing an edit ----------------------------------------------------------


def test_an_edit_is_shown_as_lines_not_json(console):
    args = {"path": "a.py", "old": "def f():\n    return 1", "new": "def f():\n    return 2"}
    assert describe_tool_call("edit_file", args) == ("edit", "a.py")
    renderer = Renderer(console)
    renderer.on_event("tool_call", {"step": 1, "name": "edit_file", "arguments": args})
    renderer.close()
    text = output(console)
    assert "-     return 1" in text and "+     return 2" in text
    assert '"old"' not in text


def test_a_long_write_says_what_it_left_out():
    lines = describe_change("write_file", {"path": "a", "content": "x\n" * 100})
    assert lines[0] == ("+", "x")
    assert "70 more lines not shown" in lines[-1][1]


@pytest.mark.parametrize("args", ["{bad", {}, {"old": 1, "new": None}])
def test_a_malformed_edit_still_renders(args):
    describe_tool_call("edit_file", args)
    assert describe_change("edit_file", args) == []


def test_square_brackets_and_escape_codes_are_shown_as_text(console):
    """`[/]` used to be a markup error, and a raw escape can redraw the prompt."""
    renderer = Renderer(console)
    nasty = "echo [/] [bold]x[/bold] \x1b[2J"
    renderer.on_event(
        "tool_call", {"step": 1, "name": "run_shell", "arguments": {"command": nasty}}
    )
    renderer.on_event("tool_result", {"name": "run_shell", "output": nasty})
    renderer.on_event("complete", {"summary": nasty})
    renderer.close()
    text = output(console)
    assert text.count("[/] [bold]x[/bold]") == 3
    assert "\\x1b[2J" in text


# -- what "always" covers ----------------------------------------------------


@pytest.mark.parametrize(
    "command,expected",
    [
        ("ls && rm -r src", ("ls", "rm")),
        ('python -c "a; b"', ("python",)),
        ("python x.py 2>&1 | tail -5", ("python", "tail")),
        ("A=1 pytest -q > out.txt; ls", ("pytest", "ls")),
        ("git add .\ngit commit", ("git",)),
        ("echo $(rm x)", None),
        ("echo `rm x`", None),
        ("for f in *; do rm $f; done", None),
        ("(cd a && ls)", None),
        ("cat <<EOF\nx\nEOF", None),
        ('echo "a\\" & del x & echo "', None),
        ("echo ^\" & del x", None),
        ("C:\\py\\python.exe x", None),
        ("'unbalanced", None),
        ("", None),
    ],
)
def test_command_programs(command, expected):
    assert command_programs(command) == expected


def test_single_quotes_are_not_trusted_on_windows(monkeypatch):
    monkeypatch.setattr("agent.permissions.os.name", "nt")
    assert command_programs("echo ' & del x & echo '") is None


class Recorder:
    def __init__(self):
        self.seen = []

    def __call__(self, request):
        self.seen.append(request)
        return Decision.ALWAYS


def test_always_for_one_program_does_not_cover_a_second(tmp_path):
    ask = Recorder()
    gate = PermissionGate(LocalExecutor(tmp_path), root=tmp_path, approver=ask)
    gate.run_shell("git --version")
    gate.run_shell("git --version && python --version")
    assert len(ask.seen) == 2
    gate.run_shell("python --version")  # both are approved by now
    assert len(ask.seen) == 2


def test_always_for_edits_here_does_not_cover_the_rest_of_the_disk(tmp_path):
    root, outside, other = (tmp_path / n for n in ("root", "outside", "other"))
    for folder in (root, outside, other):
        folder.mkdir()
    ask = Recorder()
    gate = PermissionGate(LocalExecutor(root), root=root, approver=ask)
    gate.write_file("a.txt", "1")
    gate.write_file("b.txt", "1")
    assert len(ask.seen) == 1
    gate.write_file(str(outside / "a.txt"), "1")
    gate.write_file(str(outside / "b.txt"), "1")
    assert len(ask.seen) == 2, "allowed for that folder"
    gate.write_file(str(other / "a.txt"), "1")
    assert len(ask.seen) == 3, "and only that folder"


def test_the_prompt_says_what_always_means(console, monkeypatch):
    monkeypatch.setattr("agent.ui._read_answer", lambda: "a")
    ask = make_approver(console)
    ask(Request("write", "/p/a.py", Risk.MODIFIES, root="/p"))
    ask(Request("run", "python app.py", Risk.MODIFIES, root="/p"))
    text = output(console)
    assert "stop asking about all file edits in this project folder" in text
    assert "stop asking about `python` commands" in text
    assert "allow *" not in text


# -- typing an instruction where a yes or no was expected --------------------


@pytest.mark.parametrize("act", ["run", "write"])
def test_an_instruction_at_the_prompt_reaches_the_model(tmp_path, console, monkeypatch, act):
    """As a user message: a model ignores orders that arrive as tool output."""
    from agent.loop import agent_loop
    from tests.fake_llm import FakeClient, tool_call, turn

    asked = []
    monkeypatch.setattr("agent.ui._read_answer", lambda: asked.append(1) or "Call it only MyTodo")
    gate = PermissionGate(LocalExecutor(tmp_path), root=tmp_path, approver=make_approver(console))
    first = (
        tool_call("run_shell", {"command": "mkdir wrong"}, "a")
        if act == "run"
        else tool_call("write_file", {"path": "wrong", "content": "x"}, "a")
    )
    client = FakeClient(
        [
            turn(
                first,
                tool_call("write_file", {"path": "also-wrong", "content": "x"}, "b"),
                tool_call("task_complete", {"summary": "all done"}, "c"),
            ),
            turn(tool_call("task_complete", {"summary": "ok"}, "d")),
        ]
    )
    result = agent_loop("make a project", gate, client=client)

    assert client.calls[1][-1] == {"role": "user", "content": "Call it only MyTodo"}
    assert result.steps == 2, "it claimed to be done before reading the reply"
    assert not list(tmp_path.iterdir()), "typing something is not approval"
    assert len(asked) == 1, "asked about work the user had just redirected"
    assert gate.take_replies() == [], "handed over once"


@pytest.mark.parametrize("answer", ["n", "no", "NO", "x", "yy"])
def test_a_plain_no_or_a_slip_is_just_a_no(console, monkeypatch, answer):
    monkeypatch.setattr("agent.ui._read_answer", lambda: answer)
    request = Request(action="run", detail="make", risk=Risk.MODIFIES)
    assert make_approver(console)(request) is Decision.NO
    assert request.reply == ""
