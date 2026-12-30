"""Commands that keep running while the agent carries on: dev servers, watchers.

`run_shell` waits for a command to finish, which a server never does, so the agent
could write an app but never see it work. These tools start one, report when it is
answering, and stop it.

Given to the agent by the CLI, not part of TOOLS: the benchmark's tools stay the same,
so its scores stay comparable.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .sandbox import Executor, SandboxError, stop_process_tree
from .tools import truncate

MAX_RUNNING = 5
READY_SECONDS = 30  # for a port to answer
SETTLE_SECONDS = 3  # without a port: long enough to see it fail at once
KEEP_CHARS = 100_000  # of output for each command; a chatty server runs for hours
SHOW_CHARS = 4_000


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_ID = {"id": {"type": "string", "description": "The id start_background gave, e.g. 'bg1'."}}

BACKGROUND_TOOLS = [
    _tool(
        "start_background",
        "Start a command that does not finish by itself, such as a dev server or a "
        "watcher, and leave it running while you carry on. Use this, never run_shell, for "
        "servers. Pass the port it listens on to wait until it answers; then request a page "
        "with run_shell (e.g. curl) to check that it really works. Stop it when you are "
        "done, unless the user will want to open it.",
        {
            "command": {"type": "string", "description": "Command to run."},
            "port": {
                "type": ["integer", "string"],
                "description": "Port it will listen on, if it is a server.",
            },
        },
        ["command"],
    ),
    _tool(
        "background_output",
        "What a background command has printed lately, and whether it is still running.",
        _ID,
        ["id"],
    ),
    _tool("stop_background", "Stop a background command and everything it started.", _ID, ["id"]),
]


@dataclass
class Background:
    """One background command, as it is now."""

    id: str
    command: str
    running: bool
    exit_code: int | None = None
    output: str = ""
    port: int | None = None


class LocalProcess:
    """A command on this machine, its output kept in memory up to a limit."""

    def __init__(self, id: str, command: str, proc: subprocess.Popen):
        self.id, self.command, self.proc = id, command, proc
        self._output = ""
        self._lock = threading.Lock()
        # Read all the time: a full pipe would stop the server mid-request.
        threading.Thread(target=self._collect, daemon=True).start()

    def _collect(self) -> None:
        assert self.proc.stdout is not None
        try:
            while chunk := self.proc.stdout.read1(4096):  # type: ignore[attr-defined]
                with self._lock:
                    text = self._output + chunk.decode("utf-8", errors="replace")
                    self._output = text[-KEEP_CHARS:]
        except (OSError, ValueError):
            pass  # closed because it was stopped

    def state(self) -> Background:
        code = self.proc.poll()
        with self._lock:
            return Background(self.id, self.command, code is None, code, self._output)

    def stop(self) -> None:
        stop_process_tree(self.proc)


def _port(value: Any) -> int | None:
    try:
        port = int(value)
    except (TypeError, ValueError):
        return None
    return port if 0 < port < 65_536 else None


def _describe(state: Background) -> str:
    status = "running" if state.running else f"not running (exit code {state.exit_code})"
    output = truncate(state.output.replace("\r\n", "\n").strip(), SHOW_CHARS)
    return f"{state.id}: {status}\n--- output ---\n{output or '(nothing yet)'}"


def make_background_handlers(executor: Executor) -> dict[str, Callable[[dict[str, Any]], str]]:
    """Tool handlers for agent_loop's extra_tool_handlers hook.

    Everything goes through the executor, so starting one is approved like any other
    command and happens in the container when there is one.
    """

    def start(args: dict[str, Any]) -> str:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return "Error: start_background needs a 'command'."
        port = _port(args.get("port"))
        if args.get("port") not in (None, "") and port is None:
            return "Error: 'port' must be a number from 1 to 65535."
        running = [b for b in executor.list_background() if b.running]
        for other in running:
            if other.command.strip() == command.strip():
                return f"Already running as {other.id}; stop it first to restart it."
        if len(running) >= MAX_RUNNING:
            return f"Error: {MAX_RUNNING} are already running. Stop one with stop_background."
        if port and executor.port_open(port):
            # Otherwise whatever has it would answer, and pass for this one.
            return (
                f"Error: something is already listening on port {port}, so this was not "
                f"started. Use another port. Do not stop a program you did not start."
            )

        id = executor.start_background(command, port)
        ready = False
        try:
            deadline = time.monotonic() + (READY_SECONDS if port else SETTLE_SECONDS)
            while time.monotonic() < deadline:
                if not executor.background(id).running:
                    break
                if port and executor.port_open(port):
                    ready = True
                    break
                time.sleep(0.3)
        except KeyboardInterrupt:
            executor.stop_background(id)
            raise

        state = executor.background(id)
        if not state.running:
            return f"Error: it stopped by itself.\n{_describe(state)}"
        if ready:
            return f"It is answering on port {port}.\n{_describe(state)}"
        if port:
            return (
                f"Still running, but nothing answers on port {port} after {READY_SECONDS}s. "
                f"Check the output: it may use another port.\n{_describe(state)}"
            )
        return _describe(state)

    def output(args: dict[str, Any]) -> str:
        return _describe(executor.background(str(args.get("id") or "")))

    def stop(args: dict[str, Any]) -> str:
        id = str(args.get("id") or "")
        executor.stop_background(id)
        return f"Stopped {id}."

    def readable(handler: Callable[[dict[str, Any]], str]) -> Callable[[dict[str, Any]], str]:
        def run(args: dict[str, Any]) -> str:
            try:
                return handler(args)
            except SandboxError as exc:
                return f"Error: {exc}"

        return run

    return {
        "start_background": readable(start),
        "background_output": readable(output),
        "stop_background": readable(stop),
    }


def no_such(id: str) -> SandboxError:
    return SandboxError(
        f"no background command {id!r}. They end when dietcode closes; start it again."
    )
