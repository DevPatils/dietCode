"""Background commands, against real processes on this machine and in a container."""

from __future__ import annotations

import socket
import subprocess
import sys
import time

import pytest

from agent import background
from agent.background import BACKGROUND_TOOLS, make_background_handlers
from agent.permissions import Decision, Mode, PermissionGate, Policy, Risk, classify
from agent.sandbox import DockerExecutor, LocalExecutor, SandboxError
from agent.tools import TOOL_NAMES

PYTHON = f'"{sys.executable}"'


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(condition, seconds: float = 10) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.1)
    return False


@pytest.fixture
def local(tmp_path):
    executor = LocalExecutor(tmp_path)
    yield executor
    executor.close()


def test_a_server_starts_answers_and_stops(local, tmp_path):
    (tmp_path / "index.html").write_text("it works")
    port = free_port()
    tools = make_background_handlers(local)
    command = f"{PYTHON} -m http.server {port} --bind 127.0.0.1"

    said = tools["start_background"]({"command": command, "port": str(port)})
    assert "answering on port" in said and "bg1: running" in said
    # The agent carries on, and can use it.
    page = local.run_shell(
        f"{PYTHON} -c \"import urllib.request as u; "
        f"print(u.urlopen('http://127.0.0.1:{port}/').read())\""
    )
    assert "it works" in page.stdout
    assert until(lambda: "GET / " in tools["background_output"]({"id": "bg1"}))
    assert "Already running as bg1" in tools["start_background"]({"command": command})

    assert tools["stop_background"]({"id": "bg1"}) == "Stopped bg1."
    assert until(lambda: not local.port_open(port)), "the program, not just its shell"
    assert not local.background("bg1").running


def test_closing_dietcode_stops_everything(local):
    port = free_port()
    local.start_background(f"{PYTHON} -m http.server {port} --bind 127.0.0.1", port)
    assert until(lambda: local.port_open(port))
    local.close()
    assert until(lambda: not local.port_open(port))


def test_one_that_fails_at_once_says_why(local):
    said = make_background_handlers(local)["start_background"](
        {"command": f"{PYTHON} -c \"import sys; print('no such module'); sys.exit(3)\"", "port": 1}
    )
    assert said.startswith("Error: it stopped by itself") and "exit code 3" in said
    assert "no such module" in said


def test_a_port_already_taken_is_not_mistaken_for_success(local):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        said = make_background_handlers(local)["start_background"]({"command": "x", "port": port})
    assert said.startswith("Error: something is already listening")
    assert local.list_background() == []


def test_a_wrong_port_is_reported_with_the_output(local, monkeypatch):
    monkeypatch.setattr(background, "READY_SECONDS", 1.5)
    said = make_background_handlers(local)["start_background"](
        {"command": f"{PYTHON} -c \"import time; print('on 5173'); time.sleep(60)\"",
         "port": free_port()}
    )
    assert "nothing answers" in said and "on 5173" in said


def test_ctrl_c_while_it_starts_stops_it(local, monkeypatch):
    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(background.time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        make_background_handlers(local)["start_background"](
            {"command": f"{PYTHON} -c \"import time; time.sleep(60)\""}
        )
    assert not local.background("bg1").running


def test_a_chatty_server_neither_blocks_nor_fills_memory(local, monkeypatch):
    monkeypatch.setattr(background, "KEEP_CHARS", 5_000)
    id = local.start_background(f"{PYTHON} -c \"[print('x' * 99) for _ in range(20000)]; print('end')\"")
    assert until(lambda: local.background(id).output.rstrip().endswith("end"), 20)
    assert len(local.background(id).output) <= 5_000


@pytest.mark.parametrize("arguments", [{}, {"command": 5}, {"command": "x", "port": "abc"}])
def test_bad_arguments_are_answered_not_raised(local, arguments):
    assert make_background_handlers(local)["start_background"](arguments).startswith("Error:")


def test_an_id_from_before_a_restart_is_explained(local):
    tools = make_background_handlers(local)
    for name in ("background_output", "stop_background"):
        assert "start it again" in tools[name]({"id": "bg7"})


def test_starting_one_is_asked_about_like_any_command(tmp_path):
    asked = []

    def no(request):
        asked.append(request)
        return Decision.NO

    gate = PermissionGate(LocalExecutor(tmp_path), root=tmp_path, approver=no)
    with pytest.raises(SandboxError, match="Denied"):
        gate.start_background("npm run dev", 3000)
    assert "background" in asked[0].why
    assert gate.list_background() == []

    gate.policy = Policy.for_mode(Mode.PLAN)
    with pytest.raises(SandboxError, match="Plan mode"):
        gate.start_background("npm run dev")
    assert len(asked) == 1, "plan mode refuses without asking"

    gate.policy = Policy.for_mode(Mode.AUTO)
    with pytest.raises(SandboxError, match="blocked"):
        gate.start_background("rm -rf src")


@pytest.mark.parametrize(
    ("command", "risk"),
    [
        ("curl http://localhost:3000/", Risk.READ_ONLY),
        ("curl -s -i localhost:8000/api/todos", Risk.READ_ONLY),
        ("curl.exe -sS http://127.0.0.1:5173", Risk.READ_ONLY),
        ("curl http://example.com/", Risk.MODIFIES),
        ("curl http://localhost.example.com/", Risk.MODIFIES),
        ("curl http://localhost@example.com/", Risk.MODIFIES),
        ("curl http://localhost:3000 http://example.com", Risk.MODIFIES),
        ("curl -X DELETE http://localhost:3000/todos/1", Risk.MODIFIES),
        ("curl -d a=1 http://localhost:3000", Risk.MODIFIES),
        ("curl -o app.py http://localhost:3000", Risk.MODIFIES),
        ("curl -so app.py http://localhost:3000", Risk.MODIFIES),
        ("curl -L http://localhost:3000", Risk.MODIFIES),
        ("curl --proxy http://example.com http://localhost", Risk.MODIFIES),
        ("curl http://localhost:3000 > app.py", Risk.MODIFIES),
        ("curl file:///etc/passwd", Risk.MODIFIES),
        ("curl http://{localhost,example.com}/", Risk.MODIFIES),
        ("curl http://localhost:3000/$(cat .env)", Risk.MODIFIES),
    ],
)
def test_only_looking_at_your_own_app_goes_unasked(command, risk):
    assert classify(command)[0] is risk


def test_the_benchmarks_tools_are_unchanged():
    assert not {t["function"]["name"] for t in BACKGROUND_TOOLS} & set(TOOL_NAMES)


def docker_available() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@pytest.mark.skipif(not docker_available(), reason="docker is not running")
def test_in_a_container():
    box = DockerExecutor()
    try:
        tools = make_background_handlers(box)
        box.run_shell("mkdir -p site && echo hello > site/index.html && cd site")
        said = tools["start_background"]({"command": "python -m http.server 8123", "port": 8123})
        assert "answering on port 8123" in said
        # Started where the last `cd` left off, like any other command.
        fetch = 'python -c "import urllib.request as u; print(u.urlopen(\'http://localhost:8123\').read())"'
        assert "hello" in box.run_shell(fetch).stdout
        assert "GET /" in tools["background_output"]({"id": "bg1"})

        # A second session attached to it cleans up after itself, and only itself.
        other = DockerExecutor(container=box.container)
        assert other.start_background("sleep 300") == "bg1"
        assert other.background("bg1").running
        other.close()
        assert not other.background("bg1").running
        assert box.background("bg1").running

        tools["stop_background"]({"id": "bg1"})
        assert not box.port_open(8123)
        assert not box.background("bg1").running
        assert "exit code 4" in tools["start_background"]({"command": "echo bad; exit 4"})
    finally:
        box.close()
