"""Terminal rendering.

Turns the loop's event stream into something readable. The loop itself stays
UI-free -- it emits events and this decides how they look, so the benchmark
adapter can run the identical loop with no console attached at all.
"""

from __future__ import annotations

import difflib
import json
import re
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from markdown_it import MarkdownIt
from rich import box as rich_box
from rich.cells import cell_len
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Heading, Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.segment import SegmentLines
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from . import __version__
from .auth import resolve_key
from .tools import parse_arguments

# Windows consoles still default to cp1252, which cannot encode any of the box
# or arrow glyphs -- printing one raises UnicodeEncodeError and takes the whole
# session down. Detect it once and fall back to ASCII rather than crash.
_UNICODE = {
    "tick": "✓", "cross": "✗", "circle": "○", "bullet": "▪",
    "arrow": "→", "prompt": "❯", "dash": "-", "dot": "·", "ellipsis": "…",
    "bar": "│",
}
_ASCII = {
    "tick": "+", "cross": "x", "circle": "o", "bullet": "*",
    "arrow": "->", "prompt": ">", "dash": "-", "dot": "-", "ellipsis": "...",
    "bar": "|",
}
_glyphs: dict[str, str] | None = None


def ascii_only() -> bool:
    """True when stdout cannot carry the decorative glyphs.

    Resolved lazily: stdout's encoding is fixed up at startup, after import.
    """
    global _glyphs
    if _glyphs is None:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        try:
            "".join(_UNICODE.values()).encode(encoding)
            _glyphs = _UNICODE
        except (UnicodeEncodeError, LookupError):
            _glyphs = _ASCII
    return _glyphs is _ASCII


def glyph(name: str) -> str:
    ascii_only()  # populates the table
    assert _glyphs is not None
    return _glyphs[name]


def use_utf8_stdout() -> None:
    """Ask for UTF-8 before anything is printed. Harmless where it already is."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError, OSError):
            pass

# How much of a tool result to show inline before collapsing it. Full output
# still goes to the model -- this is only what the human sees.
MAX_RESULT_LINES = 14
MAX_RESULT_WIDTH = 2000

# How much of a command's output to show while it is still running.
LIVE_LINES = 5
# How often a reply being written is redrawn.
REDRAW_SECONDS = 0.1

# How much of an edit to show. Longer than a tool result, because this is what
# the user is about to approve.
MAX_EDIT_LINES = 30

# --- palette ----------------------------------------------------------------
#
# Red-forward. The catch with a red theme is that red is also the universal
# "something broke" signal, so if chrome and errors share it, failures stop
# registering. Resolved by reserving *reversed* red for anything that went
# wrong -- it reads as an alarm even surrounded by red -- and giving the rest a
# ramp from bright (live) to muted (background).
#
# Written as literal markup rather than a rich Theme so any Console renders it,
# including ones tests construct themselves.
BRAND = "bold bright_red"
BORDER = "red3"
MARKER = "bright_red"       # the bullet in front of a tool call
TOOL = "bold #ff8080"       # the tool's name
DETAIL = "#b06a6a"          # its arguments
OUTPUT = "grey42"           # tool output, deliberately recessive
NOTE = "#d75f5f"            # session chatter: mounts, costs, hints
WARN = "orange3"            # recovered / deferred / trimmed: odd, not fatal
OK = "bold bright_red"      # success; the tick carries the meaning
FAIL = "bold white on red3"  # reversed, so it survives a red background
MUTED = "grey37"
# An edit is the one place green appears: added and removed have to be told
# apart at a glance. The +/- signs still carry it without colour.
ADDED = "green3"
REMOVED = "red1"


def describe_tool_call(name: str, arguments: Any) -> tuple[str, str]:
    """Render a call as the thing it does, not as JSON.

    `run_shell {"command":"ls -l","timeout":30}` is noise; `$ ls -l` is the
    information.
    """
    args, err = parse_arguments(arguments)
    if err or args is None:
        raw = arguments if isinstance(arguments, str) else json.dumps(arguments, default=str)
        return name, raw[:200]

    if name == "run_shell":
        command = str(args.get("command", ""))
        timeout = args.get("timeout")
        suffix = f"   (timeout {timeout}s)" if timeout not in (None, "", 30, "30") else ""
        return "shell", f"$ {command}{suffix}"

    if name == "start_background":
        port = f"   (port {args['port']})" if args.get("port") else ""
        return "background", f"$ {args.get('command', '')}{port}"

    if name in ("background_output", "stop_background"):
        label = "output of" if name == "background_output" else "stop"
        return label, str(args.get("id", "?"))

    if name == "write_file":
        content = args.get("content", "")
        content = content if isinstance(content, str) else str(content)
        lines = content.count("\n") + 1 if content else 0
        return "write", f"{args.get('path', '?')}   ({lines} lines, {len(content)} bytes)"

    if name == "edit_file":
        every = str(args.get("replace_all", "")).strip().lower() in ("true", "1", "yes")
        suffix = "   (every match)" if every else ""
        return "edit", f"{args.get('path', '?')}{suffix}"

    if name == "delete_file":
        return "delete", str(args.get("path", "?"))

    if name == "read_file":
        path = str(args.get("path", "?"))
        start, end = args.get("start_line"), args.get("end_line")
        if start or end:
            path += f"   (lines {start or 1}-{end or 'end'})"
        return "read", path

    if name == "update_progress":
        return "note", str(args.get("note", ""))

    if name == "task_complete":
        return "done", str(args.get("summary", ""))

    return name, json.dumps(args, default=str)[:200]


def describe_change(name: str, arguments: Any) -> list[tuple[str, str]]:
    """The lines an edit or a write changes, as (sign, text) pairs.

    Shown under the call, which puts it directly above the permission prompt:
    approving an edit means knowing what it does. Empty for any other tool.
    """
    args, err = parse_arguments(arguments)
    if err or args is None:
        return []
    if name == "write_file":
        old, new = "", args.get("content")
    elif name == "edit_file":
        old, new = args.get("old"), args.get("new")
    else:
        return []
    if not isinstance(old, str) or not isinstance(new, str):
        return []  # the tool will refuse it and say why

    diff = difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=2)
    lines = [(line[0], line[1:]) for line in list(diff)[2:] if not line.startswith("@@")]
    if len(lines) > MAX_EDIT_LINES:
        hidden = len(lines) - MAX_EDIT_LINES
        ell = glyph("ellipsis")
        lines = [*lines[:MAX_EDIT_LINES], ("", f"{ell} {hidden} more lines not shown {ell}")]
    return lines


def printable(text: str) -> str:
    """Text from a model or a file, with terminal control codes made visible.

    A raw escape sequence can move the cursor and rewrite what is on screen,
    including the command someone is being asked to approve.
    """
    return re.sub(
        r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", lambda m: f"\\x{ord(m.group()):02x}", text
    )


def _running_label(name: str, detail: str) -> str:
    """What to show on the spinner while a tool runs.

    A bare "running" tells you nothing about whether to wait or reach for
    ctrl-c; naming the command -- and for the shell, the program itself -- does.
    """
    if name == "run_shell":
        command = detail.removeprefix("$ ").split("   (timeout")[0].strip()
        # "running cd" says nothing about what is taking the time.
        command = re.sub(r"^cd\s+(\"[^\"]*\"|\S+)\s*&&\s*", "", command)
        command = printable(" ".join(command.split())) or "command"
        return f"running {command if len(command) <= 50 else command[:47] + '...'}"
    return {
        "read_file": "reading",
        "write_file": "writing",
        "edit_file": "editing",
        "delete_file": "deleting",
        "find_files": "listing files",
        "search": "searching",
        "start_background": "starting it, waiting for it to answer",
        "background_output": "reading its output",
        "stop_background": "stopping it",
        "spawn_subagent": "delegating to a subagent",
    }.get(name, f"running {name}")


def _key_advice(provider: str | None) -> str:
    """Where to go to fix a rejected key, which depends on where it came from."""
    if provider is None:
        return "save a new one with `dietcode login`"
    _key, source = resolve_key(provider)
    if source.startswith("$"):
        return (
            f"it came from {source}, set in your terminal or a .env file. "
            f"Change it there; a saved login is ignored while it is set"
        )
    return f"save a new one with `dietcode login {provider}`, or /login {provider} in a session"


def humanize_error(message: str, provider: str | None = None) -> tuple[str, str]:
    """Turn an API error into a headline and a next step.

    Raw provider errors arrive as a wall of JSON with the useful part buried in
    the middle. Returns (headline, hint); hint may be empty.
    """
    text = message or "unknown error"
    low = text.lower()

    if "rate limit" in low or "429" in low or "exceeded your current quota" in low:
        used = re.search(r"Used (\d+)", text)
        limit = re.search(r"Limit (\d+)", text)
        retry = re.search(r"try again in ([0-9hms.]+)", text)

        # Gemini's daily cap. Worth its own branch because the numbers that
        # matter are only in the QuotaFailure detail, and the generic "rate
        # limited / too many requests just now" reads as "wait a moment" when
        # the truth is "not until tomorrow, on this model".
        quota = re.search(r"limit: (\d+), model: ([\w.-]+)", text)
        daily = "perday" in low.replace("-", "")
        if quota and daily:
            allowed, model_id = quota.group(1), quota.group(2)
            if allowed == "0":
                return (
                    f"{model_id} is not available on your plan",
                    "the free tier allows 0 requests for it. Switch with /model",
                )
            return (
                f"daily quota used up for {model_id}",
                f"the free tier allows {allowed} requests a day for that model "
                f"Switch with /model, or change provider with /provider",
            )

        if "per day" in low or "tpd" in low:
            headline = "daily token quota exhausted"
            detail = (
                f"used {int(used.group(1)):,} of {int(limit.group(1)):,} tokens today"
                if used and limit
                else "the free tier resets on a rolling 24h window"
            )
            return headline, f"{detail}. Try a different model, or wait for the reset"
        headline = "rate limited"
        return headline, (
            f"retry in {retry.group(1)}" if retry else "too many requests just now"
        )

    if "request too large" in low or "error code: 413" in low:
        return (
            "too big for your plan's limit per minute",
            "use a model with a higher limit (/model), or /clear to start fresh",
        )
    if "error code: 402" in low or "insufficient funds" in low:
        return "out of credit", "add credit with your provider, or switch with /provider"
    if "api key" in low or "authentication" in low or "401" in low:
        return "API key rejected", _key_advice(provider)
    if "connection" in low or "timed out" in low or "timeout" in low:
        return "could not reach the API", "network or provider issue; retried already"
    if re.search(r"(does not|doesn't|not) support(ed)? (the )?(tool|function)", low):
        return (
            "this model cannot use tools",
            "dietcode needs them to read files and run commands. Pick another with /model",
        )
    if "model" in low and (
        "not found" in low or "does not exist" in low or "decommissioned" in low
    ):
        return "this model is not available", "pick another with /model or --model"

    # Unrecognised: show it, but keep it to one readable line.
    flattened = " ".join(text.split())
    return (flattened[:200] + "…") if len(flattened) > 200 else flattened, ""


def collapse(output: str, max_lines: int = MAX_RESULT_LINES) -> str:
    """Trim a tool result for display, keeping the head and the tail -- errors
    tend to land at the end, so a head-only cut hides the useful part."""
    if len(output) > MAX_RESULT_WIDTH:
        output = output[:MAX_RESULT_WIDTH] + " …"
    lines = output.splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    head = lines[: max_lines - 4]
    tail = lines[-3:]
    hidden = len(lines) - len(head) - len(tail)
    ell = glyph("ellipsis")
    return "\n".join([*head, f"{ell} {hidden} more lines {ell}", *tail])


# Not rich's own parser: with HTML on, "add a <div> here" loses the <div>.
_parser = MarkdownIt("commonmark", {"html": False}).enable(["strikethrough", "table"])


class _Heading(Heading):
    """On the left like everything else. Rich centres them, or puts them in a box."""

    def __rich_console__(self, _console: Any, _options: Any) -> Any:
        self.text.justify = "left"
        yield self.text


class _Markdown(Markdown):
    elements = {**Markdown.elements, "heading_open": _Heading}


def markdown(text: str, style: str = "none") -> Markdown:
    """A model's text, formatted."""
    # hyperlinks off, so the address is written out: not every terminal can click.
    shown = _Markdown("", style=style, hyperlinks=False)
    shown.markup = printable(text)
    shown.parsed = _parser.parse(shown.markup)
    for token in shown.parsed:
        for child in token.children or []:
            if child.type == "softbreak":  # keep the model's own line breaks
                child.type = "hardbreak"
    return shown


def finished_blocks(text: str) -> int:
    """How much of a reply still being written can no longer change.

    Everything before the last paragraph, list, table or code block: the next word
    may still belong to that one.
    """
    whole_lines = text[: text.rfind("\n") + 1]
    starts = [t.map[0] for t in _parser.parse(whole_lines) if t.level == 0 and t.map]
    if not starts:
        return 0
    return sum(len(line) for line in whole_lines.splitlines(keepends=True)[: starts[-1]])


def last_lines(output: str, count: int = LIVE_LINES) -> list[str]:
    """The end of a running command's output, as a terminal would be showing it."""
    lines = []
    for line in output.replace("\r\n", "\n").split("\n"):
        # A progress bar redraws itself by going back to the start of its line.
        line = line.rstrip("\r").rpartition("\r")[2]
        line = printable(_strip_ansi(line).expandtabs(4)).rstrip()
        if line:
            lines.append(line)
    return lines[-count:]


class Renderer:
    """Consumes loop events and draws them."""

    def __init__(
        self, console: Console, show_steps: bool = False, provider: str | None = None
    ):
        self.console = console
        self.provider = provider  # for advice about a rejected key
        self.show_steps = show_steps
        self._status: Any = None
        self._streaming = False
        self._reply = ""  # the part of a streamed reply not printed for good yet
        self._reply_live: Live | None = None
        self._drawing = threading.RLock()  # one at a time: redrawing, or printing above
        self._reply_started = False
        self._reply_spinner = Spinner("dots", Text("writing", style=DETAIL), style=MARKER)
        self._output: str | None = None  # None: what is running is not a command
        self._label = ""
        self._started = 0.0
        self._timer: Any = None

    # -- spinner ------------------------------------------------------------

    def _stop_status(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._status is not None:
            self._status.stop()
            self._status = None

    def _start_status(self, label: str, shows_output: bool = False) -> None:
        self._stop_status()
        self._label = label
        self._output = "" if shows_output else None
        self._started = time.monotonic()
        self._status = self.console.status(
            self._status_text(), spinner="dots", spinner_style=MARKER
        )
        self._status.start()
        self._tick_timer()

    def _status_text(self) -> str:
        elapsed = time.monotonic() - self._started
        clock = f" [{MUTED}]{elapsed:.0f}s[/{MUTED}]" if elapsed >= 2 else ""
        hint = f" [{MUTED}](ctrl-c to interrupt)[/{MUTED}]" if elapsed >= 12 else ""
        return f"[{DETAIL}]{self._label}[/{DETAIL}]{clock}{hint}"

    def _status_view(self) -> RenderableType:
        lines = last_lines(self._output) if self._output else []
        if not lines:
            return self._status_text()
        return Group(
            Text.from_markup(self._status_text()),
            *[Text(line, style=OUTPUT, no_wrap=True, overflow="ellipsis") for line in lines],
        )

    def on_output(self, text: str) -> None:
        """What the running command just printed. Shown under the spinner, and gone
        when it finishes: the result is printed then."""
        if self._status is None or self._output is None:
            return  # a search or a file tool: its result is all there is to see
        self._output = (self._output + text)[-8_000:]
        try:
            self._status.update(self._status_view())
        except Exception:  # noqa: BLE001 - a repaint failure must not kill a run
            pass

    def _tick_timer(self) -> None:
        """Refresh the elapsed counter once a second.

        A frozen 'running' after twenty seconds is indistinguishable from a
        hang; a ticking one is obviously still working.
        """
        if self._status is None:
            return
        self._timer = threading.Timer(1.0, self._tick)
        self._timer.daemon = True
        self._timer.start()

    def _tick(self) -> None:
        if self._status is None:
            return
        try:
            self._status.update(self._status_view())
        except Exception:  # noqa: BLE001 - a repaint failure must not kill a run
            return
        self._tick_timer()

    def close(self) -> None:
        self._end_stream()
        self._stop_status()

    @property
    def busy(self) -> bool:
        return self._status is not None

    def resume(self) -> None:
        """Put the spinner back after a question interrupted it."""
        self._start_status(self._label, shows_output=self._output is not None)

    # -- a reply as it is written ---------------------------------------------

    def _reply_view(self) -> RenderableType:
        """The block being written now, with the spinner under it."""
        lines = self.console.render_lines(markdown(self._reply), pad=False)
        # Never taller than the window: what scrolls off cannot be redrawn.
        lines = lines[-max(3, min(20, self.console.height - 5)) :]
        return Group(SegmentLines(lines, new_lines=True), self._reply_spinner)

    def _redraw(self, live: Live) -> None:
        """Keep the reply on screen up to date until it is finished.

        Not Live's own refresh: it does not wait for a print to finish, so it could
        move the cursor from under one and have a finished block erased.
        """
        while True:
            time.sleep(REDRAW_SECONDS)
            with self._drawing:
                if self._reply_live is not live:
                    return
                try:
                    live.refresh()
                except Exception:  # noqa: BLE001 - a repaint failure must not kill a run
                    return

    def _print_reply(self, text: str) -> None:
        if not text.strip():
            return
        lines = self.console.render_lines(markdown(text), pad=False)
        # Some blocks bring blank lines of their own; between two there is one.
        while lines and not "".join(s.text for s in lines[0]).strip():
            del lines[0]
        while lines and not "".join(s.text for s in lines[-1]).strip():
            del lines[-1]
        if self._reply_started:
            self.console.print()
        self._reply_started = True
        self.console.print(SegmentLines(lines, new_lines=True), end="")

    # -- events -------------------------------------------------------------

    def _end_stream(self) -> None:
        """Close off a partial streamed line so the next output starts clean."""
        if not self._streaming:
            return
        self._streaming = False
        if self._reply_live is None:
            self.console.print()
            return
        with self._drawing:
            rest, self._reply = self._reply, ""
            self._reply_live.stop()
            self._reply_live = None
            self._print_reply(rest)
            self._reply_started = False

    def on_event(self, event: str, payload: dict[str, Any]) -> None:
        if event != "assistant_delta":
            self._end_stream()
        handler = getattr(self, f"_on_{event}", None)
        if handler is not None:
            handler(payload)

    def _on_assistant_delta(self, payload: dict[str, Any]) -> None:
        text = payload.get("text", "")
        if not text:
            return
        if not self._streaming:
            self._stop_status()
            self._streaming = True
            if self.console.is_terminal and not self.console.is_dumb_terminal:
                self._reply_live = Live(
                    get_renderable=self._reply_view,
                    console=self.console,
                    transient=True,
                    auto_refresh=False,
                )
                self._reply_live.start()
                threading.Thread(
                    target=self._redraw, args=(self._reply_live,), daemon=True
                ).start()
        if self._reply_live is None:
            # Going to a file or another program: as it comes, with nothing redrawn.
            # Raw, not markup: a stray '[' would be parsed as a rich style tag.
            self.console.print(text, end="", markup=False, highlight=False)
            return
        with self._drawing:
            self._reply += text
            if "\n" in text and (done := finished_blocks(self._reply)):
                finished, self._reply = self._reply[:done], self._reply[done:]
                self._print_reply(finished)

    def _on_step_start(self, payload: dict[str, Any]) -> None:
        if self.show_steps:
            self._stop_status()
            dash = glyph("dash")
            self.console.print(
                f"[{MUTED}]{dash} step {payload['step']}/{payload['max_steps']} "
                f"{dash}[/{MUTED}]"
            )
        # The step counter belongs on the spinner even when --steps is off: it
        # is the only signal of how much budget a long task has left.
        self._start_status(f"thinking [{MUTED}]step {payload['step']}/{payload['max_steps']}[/{MUTED}]")

    def _on_assistant_text(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        text = payload["text"].strip()
        if text:
            self.console.print(markdown(text))

    def _on_recovered_tool_calls(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            f"[{WARN}]![/{WARN}] [{MUTED}]model wrote {payload['count']} tool call(s) "
            f"as text; recovered[/{MUTED}]"
        )

    def _on_tool_call(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        label, detail = describe_tool_call(payload["name"], payload["arguments"])
        if payload["name"] == "task_complete":
            return  # rendered by _on_complete instead
        marker = glyph("bullet")
        # Text, not markup: code is full of square brackets, and `[/]` in a
        # command would otherwise be a markup error that ends the run.
        self.console.print(
            Text.assemble(
                (marker, MARKER), " ", (label, TOOL), "  ", (printable(detail), DETAIL)
            )
        )
        styles = {"+": ADDED, "-": REMOVED}
        for sign, line in describe_change(payload["name"], payload["arguments"]):
            self.console.print(
                Text(f"  {sign or ' '} {printable(line)}", style=styles.get(sign, MUTED))
            )
        self._start_status(
            escape(_running_label(payload["name"], detail)),
            shows_output=payload["name"] in ("run_shell", "spawn_subagent"),
        )

    def _on_tool_result(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        output = payload["output"]
        failed = output.startswith("Error:") or (
            output.startswith("exit_code: ") and not output.startswith("exit_code: 0")
        )
        body = collapse(output)
        if not body.strip():
            return
        style = "red1" if failed else OUTPUT
        bar = glyph("bar")
        for line in body.splitlines():
            self.console.print(Text.assemble((bar, MUTED), " ", (printable(line), style)))

    def _on_verifying(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            f"[{MUTED}]checking it really is done: {escape(payload['command'])}[/{MUTED}]"
        )
        self._start_status(
            f"running {escape(payload['command'].split()[0])}", shows_output=True
        )

    def _on_verified(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(f"[{OK}]{glyph('tick')}[/{OK}] [{MUTED}]it passes[/{MUTED}]")

    def _on_verification_failed(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            f"[{WARN}]![/{WARN}] [{MUTED}]{escape(payload['command'])} still fails "
            f"(exit {payload['exit_code']}); sent it back to fix it[/{MUTED}]"
        )

    def _on_completion_deferred(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            f"[{WARN}]![/{WARN}] [{MUTED}]claimed done in the same turn as the work; "
            f"asked it to check the results first[/{MUTED}]"
        )

    def _on_complete(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        summary = payload.get("summary") or "done"
        # The model writes these in markdown, tables included.
        row = Table.grid(padding=(0, 1))
        row.add_column()
        row.add_column(ratio=1)
        row.add_row(Text(glyph("tick"), style=OK), markdown(summary, NOTE))
        self.console.print()
        self.console.print(row)

    def _on_stopped(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        # Answering a question in prose is a perfectly good outcome -- the reply
        # has already been printed. Only a silent stop is worth flagging.
        if not payload.get("text", "").strip():
            self.console.print(
                f"\n[{WARN}]{glyph('circle')} stopped without doing anything[/{WARN}]"
            )

    def _on_context_trimmed(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        if not payload.get("dropped"):
            return
        self.console.print(
            f"[{WARN}]![/{WARN}] [{MUTED}]dropped {payload['dropped']} old messages to "
            f"stay within the context limit[/{MUTED}]"
        )

    def _on_plan_limit(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            f"  [{MUTED}]your plan allows {payload['allowed']:,} tokens a minute; keeping the "
            f"conversation under {payload['budget']:,}[/{MUTED}]"
        )

    def _on_compacting(self, _payload: dict[str, Any]) -> None:
        self._start_status("summarising the conversation to free up space")

    def _on_compacted(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            f"[{NOTE}]compacted: {short_count(payload['before'])} {glyph('arrow')} "
            f"{short_count(payload['after'])} tokens[/{NOTE}] "
            f"[{MUTED}]older messages are now a summary[/{MUTED}]"
        )

    def _on_compact_failed(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            Text.assemble(
                ("!", WARN), " ",
                ("could not summarise, so old messages may be dropped instead: ", MUTED),
                (printable(collapse(payload["message"], 1))[:160], MUTED),
            )
        )

    def _on_budget_exhausted(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            f"\n[{FAIL}] {glyph('cross')} token budget spent "
            f"({payload['tokens']:,}) [/{FAIL}] "
            f"[{MUTED}]raise it with --max-tokens[/{MUTED}]"
        )

    def _on_repeat_warning(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            f"[{WARN}]![/{WARN}] [{MUTED}]same {payload['name']} call, same result, "
            f"{payload['count']} times; told it to try something else[/{MUTED}]"
        )

    def _on_stuck(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            f"\n[{FAIL}] {glyph('cross')} stopped: going in circles [/{FAIL}] "
            f"[{MUTED}]the same call gave the same result {payload['count']} times"
            f"[/{MUTED}]"
        )

    def _on_max_iterations(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        self.console.print(
            f"\n[{FAIL}] {glyph('cross')} hit the {payload['step']}-step limit [/{FAIL}] "
            f"[{MUTED}]raise it with --max-iterations[/{MUTED}]"
        )

    def _on_error(self, payload: dict[str, Any]) -> None:
        self._stop_status()
        headline, hint = humanize_error(payload["message"], self.provider)
        self.console.print(f"\n[{FAIL}] {glyph('cross')} {escape(headline)} [/{FAIL}]")
        if hint:
            self.console.print(f"  [{MUTED}]{escape(hint)}[/{MUTED}]")


# The wordmark, and a plain fallback for consoles that cannot draw blocks.
_LOGO = r"""
 ██████╗ ██╗███████╗████████╗ ██████╗ ██████╗ ██████╗ ███████╗
 ██╔══██╗██║██╔════╝╚══██╔══╝██╔════╝██╔═══██╗██╔══██╗██╔════╝
 ██║  ██║██║█████╗     ██║   ██║     ██║   ██║██║  ██║█████╗
 ██║  ██║██║██╔══╝     ██║   ██║     ██║   ██║██║  ██║██╔══╝
 ██████╔╝██║███████╗   ██║   ╚██████╗╚██████╔╝██████╔╝███████╗
 ╚═════╝ ╚═╝╚══════╝   ╚═╝    ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝
""".strip("\n")

_LOGO_ASCII = r"""
  ___  _ ___ _____ ___ ___  ___  ___
 |   \| | __|_   _/ __/ _ \|   \| __|
 | |) | | _|  | || (_| (_) | |) | _|
 |___/|_|___| |_| \___\___/|___/|___|
""".strip("\n")

# Bright at the top, deepening downwards. Reads as lit-from-above rather than a
# flat block of red.
_LOGO_RAMP = ["#ff8a80", "#ff5252", "#ff1744", "#e51230", "#c20e26", "#96091d"]


def logo_lines() -> list[Text]:
    """The wordmark as individual lines, so it can sit in a column."""
    art = _LOGO_ASCII if ascii_only() else _LOGO
    return [
        Text(line, style=_LOGO_RAMP[min(i, len(_LOGO_RAMP) - 1)])
        for i, line in enumerate(art.splitlines())
    ]


def logo() -> Text:
    """The wordmark, coloured as a vertical gradient."""
    text = Text()
    for line in logo_lines():
        text.append_text(line)
        text.append("\n")
    return text


# cell_len, not len: rich measures some of these box/block glyphs as wider than
# one column, and sizing the column with len() truncates the wordmark.
LOGO_WIDTH = max(cell_len(line) for line in _LOGO.splitlines())


def recent_activity(mounts: list[tuple[str, str]], limit: int = 3) -> list[str]:
    """What the agent last left behind in the mounted folder.

    Genuinely useful rather than decorative: it answers "did my files actually
    land?" without leaving the prompt -- the question that cost real work here
    more than once.
    """
    if not mounts:
        return []
    from pathlib import Path

    try:
        root = Path(mounts[0][0])
        files = [p for p in root.iterdir() if p.is_file()]
    except OSError:
        return []
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [f"{p.name}  ({p.stat().st_size:,}b)" for p in files[:limit]]


def context_percent(used: int, budget: int) -> int:
    """How much of the context budget is still free, as a percentage."""
    if budget <= 0:
        return 100
    return max(0, min(100, round((1 - used / budget) * 100)))


def short_count(tokens: int) -> str:
    """31204 -> 31k, 1240 -> 1.2k."""
    if tokens < 1_000:
        return str(tokens)
    return f"{tokens / 1000:.1f}k" if tokens < 9_950 else f"{tokens / 1000:.0f}k"


def status_bar(
    location: str,
    sandbox: str,
    model: str,
    context_left: int,
    width: int = 80,
    hint: str = "",
    context_detail: str = "",
) -> str:
    """The pinned line under the input: shortcuts on the left, state on the
    right. Raw ANSI because prompt_toolkit renders this, not rich."""
    esc = "\x1b["
    dim, red, orange, green, reset = (
        f"{esc}38;5;244m",
        f"{esc}38;5;203m",
        f"{esc}38;5;208m",
        f"{esc}38;5;114m",
        f"{esc}0m",
    )
    # Green while there is room, orange as it tightens, red when trimming is
    # imminent -- the number matters most exactly when it is small.
    ctx_colour = green if context_left > 50 else orange if context_left > 20 else red

    help_text = "/help for commands"
    # The bare percentage next to the model name was not understood, so the words
    # go last: the hint gives way first, then the detail.
    left = f"context left: {context_left}%"
    state = f"{location}  {_strip_ansi(sandbox)}  {model}  "
    if context_detail:
        longer = f"{left} ({context_detail})"
        if len(help_text) + len(state) + len(longer) + 4 <= width:
            left = longer
    right_plain = f"{state}{left}"
    right = (
        f"{dim}{location}{reset}  {sandbox}  "
        f"{dim}{model}{reset}  {ctx_colour}{left}{reset}"
    )

    if hint and len(help_text) + len(hint) + len(right_plain) + 9 <= width:
        help_text = f"{help_text}  {glyph('dot')}  {hint}"
    gap = max(2, width - len(help_text) - len(right_plain) - 2)
    return f" {dim}{help_text}{reset}{' ' * gap}{right} "


def _strip_ansi(text: str) -> str:
    """Colours, cursor moves and window titles."""
    return re.sub(
        r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])", "", text
    )


# How each mode is named on screen, and what it promises. "never" is --yes.
_MODE_NAMES = {
    "manual": "asks first",
    "accept-edits": "accept edits",
    "plan": "plan mode",
    "auto": "auto mode",
    "never": "never asks",
}
_MODE_NOTICES = {
    "manual": "asks before anything that writes, deletes, or leaves this folder",
    "accept-edits": "edits and deletes files in this folder, asks before commands",
    "plan": "reads only, and shows you a plan before changing anything",
    "auto": "runs what it judges safe, blocks what looks risky",
    "never": "runs everything without asking",
}


def sandbox_label(
    container: str | None,
    mounts: list[tuple[str, str]],
    local: bool,
    mode: str = "manual",
) -> str:
    """How protected this session is, stated rather than alarmed about.

    Working in your own directory is the default, so it reports the protection
    that is actually in place -- the gate asks before every change. A red
    warning on every launch is one you stop reading.
    """
    esc = "\x1b["
    orange, green, reset = (
        f"{esc}38;5;208m",
        f"{esc}38;5;114m",
        f"{esc}0m",
    )
    if local:
        colour = {"manual": green, "plan": green, "never": f"{esc}38;5;203m"}.get(mode, orange)
        return f"{colour}{_MODE_NAMES[mode]}{reset}"
    if mounts:
        return f"{green}sandboxed{reset} {orange}+ mounted{reset}"
    return f"{green}sandboxed{reset}"


# Kept short so they fit the guide column without being cut mid-word.
TIPS = [
    "Describe a task, it runs until done.",
    "Be specific; it can install & test.",
    f"[{TOOL}]/help[/{TOOL}] for commands, [{TOOL}]/exit[/{TOOL}] to quit.",
]


def banner(
    console: Console,
    model: str,
    sandbox: str,
    mounts: list[tuple[str, str]],
    local: bool,
    mode: str = "manual",
) -> None:
    _print_panel(
        console,
        _identity_block(model, sandbox, mounts, local, mode),
        _guide_block(mounts, local),
    )

    # The one-line notice under the panel, where Claude Code puts its news.
    if local:
        # Working in your own files is the normal case now, so this reports the
        # protection rather than raising an alarm. The genuinely dangerous state
        # is --yes, which the CLI shouts about separately.
        console.print(
            f" [{NOTE}]{glyph('arrow')}[/{NOTE}] [{MUTED}]working in your files "
            f"{glyph('dot')} {_MODE_NOTICES[mode]}[/{MUTED}]\n",
            no_wrap=True,
            overflow="ellipsis",
        )
    elif not mounts:
        console.print(
            f" [{WARN}]{glyph('arrow')}[/{WARN}] [{MUTED}]nothing mounted "
            f"{glyph('dot')} files vanish on exit "
            f"{glyph('dot')} use --mount DIR to keep them[/{MUTED}]\n",
            no_wrap=True,
            overflow="ellipsis",
        )
    else:
        console.print(
            f" [{NOTE}]{glyph('arrow')}[/{NOTE}] [{MUTED}]files land in "
            f"{_shorten(mounts[0][0], max(20, console.width - 22))}[/{MUTED}]\n",
            no_wrap=True,
            overflow="ellipsis",
        )


def welcome(console: Console) -> None:
    """The first screen for someone with no key yet: what this is, what is next."""
    steps = [
        ("Paste an API key", "from any AI provider"),
        ("Pick a model", "both are remembered"),
        ("Describe a task", "it asks before changing files"),
    ]
    left = [
        *logo_lines(),
        Text(""),
        Text("a coding agent for your terminal", style=NOTE),
    ]
    right = [Text("Welcome! Three steps to start", style=BRAND)]
    for number, (step, detail) in enumerate(steps, 1):
        right.append(Text(f"{number}. {step}", style=TOOL))
        right.append(Text(f"   {detail}", style=MUTED))
    _print_panel(console, left, right)


def _print_panel(console: Console, left: list[Text], right: list[Text]) -> None:
    # Two columns only when the guide column stays readable; stacked otherwise.
    # A squeezed two-column layout is worse than an honest single one.
    if _guide_width(console.width) >= 34:
        body: Any = _side_by_side(left, right, console.width)
    else:
        body = Group(*left, Text(""), *right)

    console.print()
    console.print(
        Panel(
            body,
            title=f"[{BRAND}]dietcode[/{BRAND}] [{MUTED}]v{__version__}[/{MUTED}]",
            title_align="left",
            border_style=BORDER,
            padding=(1, 2),
            box=rich_box.ASCII if ascii_only() else rich_box.ROUNDED,
        )
    )


def _shorten(text: str, width: int) -> str:
    return text if len(text) <= width else "..." + text[-(width - 3) :]


def _identity_block(
    model: str,
    sandbox: str,
    mounts: list[tuple[str, str]],
    local: bool,
    mode: str = "manual",
) -> list[Text]:
    """Left column: the wordmark, then what this session actually is."""
    lines: list[Text] = list(logo_lines())
    lines.append(Text(""))

    lines.append(
        Text.from_markup(
            f"[{NOTE}]{model}[/{NOTE}] [{MUTED}]{glyph('dot')}[/{MUTED}] "
            + (
                f"[{DETAIL}]{_MODE_NAMES[mode]}[/{DETAIL}]"
                if local
                else f"[{DETAIL}]sandboxed[/{DETAIL}]"
            )
        )
    )
    # `sandbox` is the container name when there is one, the working directory
    # otherwise -- either way it is the answer to "where is this happening".
    lines.append(
        Text(
            _shorten(sandbox, LOGO_WIDTH - 4) if local else f"container {sandbox[:26]}",
            style=MUTED,
        )
    )
    for host, target in mounts:
        lines.append(
            Text.from_markup(
                f"[{MUTED}]{target} {glyph('arrow')} {_shorten(host, LOGO_WIDTH - 14)}[/{MUTED}]"
            )
        )
    return lines


def _guide_block(mounts: list[tuple[str, str]], local: bool) -> list[Text]:
    """Right column: how to start, and what is already here."""
    lines = [Text.from_markup(f"[{TOOL}]Tips for getting started[/{TOOL}]")]
    for tip in TIPS:
        lines.append(Text.from_markup(f"[{DETAIL}]{tip}[/{DETAIL}]"))

    lines.append(Text(""))
    lines.append(Text.from_markup(f"[{TOOL}]Recent activity[/{TOOL}]"))
    recent = recent_activity(mounts)
    if recent:
        for entry in recent:
            lines.append(Text(entry, style=MUTED))
    else:
        lines.append(Text("No recent activity", style=MUTED))
    return lines


# Panel borders (2) plus its horizontal padding (2 each side).
_PANEL_CHROME = 6
# Grid padding either side of the divider, plus the divider itself.
_COLUMN_GAP = 5


def _guide_width(console_width: int) -> int:
    return console_width - _PANEL_CHROME - LOGO_WIDTH - _COLUMN_GAP


def _side_by_side(left: list[Text], right: list[Text], console_width: int) -> Table:
    """Align two ragged columns with a rule between them.

    Every column is given an explicit width. Left to itself, rich shrinks the
    fixed wordmark column to make room for the flexible one, which truncates
    the logo mid-glyph.
    """
    height = max(len(left), len(right))
    left = left + [Text("")] * (height - len(left))
    right = right + [Text("")] * (height - len(right))

    grid = Table.grid(padding=(0, 2))
    grid.add_column(width=LOGO_WIDTH, no_wrap=True, overflow="crop")
    grid.add_column(width=1, no_wrap=True)
    grid.add_column(width=_guide_width(console_width), overflow="ellipsis", no_wrap=True)
    divider = Text(glyph("bar"), style=BORDER)
    for i in range(height):
        grid.add_row(left[i], divider, right[i])
    return grid


def _read_answer() -> str:
    """Read the answer so the user can see what they typed.

    input() writes straight to the terminal while rich may still be repainting
    a spinner over the same line, so the keystrokes vanish and you end up
    answering blind. prompt_toolkit owns the line and redraws around anything
    else on screen.
    """
    try:
        if sys.stdin.isatty():
            from prompt_toolkit import prompt as pt_prompt
            from prompt_toolkit.formatted_text import ANSI

            return pt_prompt(ANSI("  \x1b[1;91m>\x1b[0m ")).strip()
        return input("  > ").strip()
    except ImportError:
        try:
            return input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            return "n"
    except (EOFError, KeyboardInterrupt):
        return "n"


def make_approver(
    console: Console,
    renderer: Renderer | None = None,
    unsure: Callable[[], bool] = lambda: False,
):
    """Build the approval prompt for host mode.

    Lives here rather than in permissions.py so the gate stays free of any
    rendering, the same way the loop is. `unsure` says whether auto mode is on,
    where being asked at all is the exception and deserves a reason.
    """
    from .permissions import Decision, Request, Risk

    risk_style = {
        Risk.READ_ONLY: DETAIL,
        Risk.MODIFIES: WARN,
        Risk.DANGEROUS: FAIL,
    }

    def ask(request: Request) -> Decision:
        busy = renderer is not None and renderer.busy
        if renderer is not None:
            renderer.close()  # stop the spinner before taking over the line
        decision = put(request)
        # Without this an approved command runs behind a blank, frozen screen.
        if busy and decision is not Decision.NO:
            renderer.resume()
        return decision

    def put(request: Request) -> Decision:
        verb = {"run": "run", "write": "write to", "read": "read", "delete": "delete"}[request.action]
        style = risk_style[request.risk]
        console.print()
        console.print(
            Text.assemble(
                (" permission ", style), " ", (verb, TOOL), " ",
                (printable(request.detail), DETAIL),
            )
        )
        if request.outside_root:
            console.print(
                f"  [{FAIL}] outside {escape(request.root)} [/{FAIL}]",
            )
        if request.risk is Risk.DANGEROUS:
            console.print(f"  [{WARN}]this is a destructive operation[/{WARN}]")
        if request.why and unsure():
            console.print(Text(f"  auto mode was not sure: {printable(request.why)}", style=WARN))

        # Enter means yes for ordinary work, because approving every read is
        # most of what this prompt does. It does not for anything destructive
        # or outside the working directory: a reflex keypress should not be
        # able to delete a tree.
        safe_default = request.risk is not Risk.DANGEROUS and not request.outside_root
        label = escape(printable(request.remember_label))
        enter = "enter" if safe_default else "y"
        console.print(
            f"  [{MUTED}][[/{MUTED}][{OK}]{enter}[/{OK}][{MUTED}]] yes  "
            f"[[/{MUTED}][{WARN}]n[/{WARN}][{MUTED}]] no[/{MUTED}]\n"
            f"  [{MUTED}][[/{MUTED}][{TOOL}]a[/{TOOL}][{MUTED}]] yes, and stop asking "
            f"about {label} until I exit[/{MUTED}]\n"
            f"  [{MUTED}]or type what to do instead[/{MUTED}]"
        )

        typed = _read_answer()
        answer = typed.lower()
        if answer in ("a", "always"):
            console.print(f"  [{OK}]allowed; not asking again about {label}[/{OK}]\n")
            return Decision.ALWAYS
        if answer in ("y", "yes") or (answer == "" and safe_default):
            console.print(f"  [{OK}]allowed[/{OK}]\n")
            return Decision.ONCE
        # Longer than a slip of the finger: it is an instruction, not a "no",
        # and dropping it left the model carrying on without it.
        if answer != "no" and len(answer) > 2:
            request.reply = typed
            console.print(f"  [{WARN}]not done; passing that on[/{WARN}]\n")
            return Decision.NO
        console.print(f"  [{WARN}]denied[/{WARN}]\n")
        return Decision.NO

    return ask


def input_rule(console: Console) -> None:
    """The rule above the prompt. prompt_toolkit's bottom toolbar closes the
    frame underneath, giving the input a top and bottom edge.

    Rules rather than a real box: a four-sided box needs a full-screen
    prompt_toolkit application, which takes over the terminal and destroys
    scrollback. Not worth losing scrollback for two vertical lines.
    """
    line = "-" if ascii_only() else "─"
    console.print(f"[{BORDER}]{line * max(4, console.width - 1)}[/{BORDER}]")


def cached_note(cached: int) -> str:
    """How much of a token count the provider had already read, and charged less for."""
    return f" ({cached:,} cached)" if cached else ""


def turn_footer(console: Console, result: Any, elapsed: float) -> None:
    m = result.metrics()
    bits = [
        f"{m['steps']} steps",
        f"{m['tool_calls']} tools",
        f"{m.get('total_tokens', 0):,} tokens{cached_note(m.get('cached_tokens', 0))}",
        f"{elapsed:.1f}s",
    ]
    if m["tool_errors"]:
        bits.append(f"[red1]{m['tool_errors']} errors[/red1]")
    if m["recovered_tool_calls"]:
        bits.append(f"[{WARN}]{m['recovered_tool_calls']} recovered[/{WARN}]")
    separator = f"[{MUTED}] %s [/{MUTED}]" % glyph("dot")
    console.print(f"[{MUTED}]%s[/{MUTED}]\n" % separator.join(bits))
