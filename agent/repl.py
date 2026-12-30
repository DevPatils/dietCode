"""Interactive session.

One container and one conversation for the whole session, so the agent
remembers what it already did and the filesystem it built is still there on the
next turn. The one-shot CLI path throws both away between tasks.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.text import Text

from .auth import (
    PROVIDERS,
    AuthError,
    default_provider,
    get_provider,
    preferred_model,
    resolve_key,
    set_default_provider,
    set_preferred_model,
)
from .commands import auth_status, choose_model, doctor, login, logout
from .loop import (
    DEFAULT_CONTEXT_BUDGET,
    DEFAULT_MAX_ITERATIONS,
    ContextMeter,
    agent_loop,
    compacted_view,
    context_in_use,
    ensure_project_context,
    estimate_tokens,
    make_client,
    summarise,
)
from .models import context_budget
from .permissions import MODE_HELP, MODE_LABEL, Mode
from .prompts import Choice, choose, confirm, interactive
from .sandbox import SandboxError
from .sessions import SessionStore, describe, fork, list_sessions
from .snapshots import SnapshotStore
from .tools import TOOL_NAMES, tools_for
from .ui import (
    BRAND,
    MUTED,
    NOTE,
    OK,
    OUTPUT,
    TOOL,
    WARN,
    Renderer,
    banner,
    cached_note,
    context_percent,
    glyph,
    input_rule,
    printable,
    sandbox_label,
    short_count,
    status_bar,
    turn_footer,
)

COMMANDS = {
    "/help": "show this help",
    "/login": "add or replace an API key, then pick a model",
    "/logout": "forget a stored key",
    "/auth": "which providers are usable",
    "/provider": "switch between your saved keys, e.g. /provider gemini",
    "/model": "pick a model; it is remembered for next time",
    "/sessions": "past sessions in this project",
    "/fork": "branch this conversation into a new session",
    "/mode": "how much it may do before asking; shift+tab switches too",
    "/undo": "put back the last file the agent changed (/undo all for everything)",
    "/changes": "files this session has changed",
    "/compact": "summarise older messages to free up space, e.g. /compact keep the API decisions",
    "/clear": "forget the conversation (the sandbox and its files stay)",
    "/servers": "what is running in the background; /servers stop ends it all",
    "/files": "list files in the working directory",
    "/cost": "tokens used so far this session",
    "/sandbox": "show the container and any mounted folders",
    "/doctor": "check this machine is set up correctly",
    "/exit": "quit (also Ctrl+D)",
}


PLACEHOLDERS = [
    'Try "add a test for the parser and make it pass"',
    'Try "find why the build is failing and fix it"',
    'Try "write a script that dedupes this csv, then run it"',
]


def _read_input(
    console: Console,
    status: Callable[[], str] | None = None,
    placeholder: str | None = None,
    on_shift_tab: Callable[[], None] | None = None,
) -> str:
    """Prompt with history, arrow-key editing, and a pinned status bar.

    Falls back to input() when prompt_toolkit is missing or stdin is not a
    terminal -- piping a script in must still work, and prompt_toolkit raises
    on a non-tty rather than degrading.

    `status` is called on every redraw, so switching mode shows at once.
    """
    marker = glyph("prompt")
    if sys.stdin.isatty():
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.filters import has_completions
            from prompt_toolkit.formatted_text import ANSI
            from prompt_toolkit.history import InMemoryHistory
            from prompt_toolkit.key_binding import KeyBindings
            from prompt_toolkit.styles import Style

            from .completion import SlashCompleter

            if not hasattr(_read_input, "_session"):
                # Only slash commands complete: every candidate starts with "/",
                # so ordinary prose never triggers a suggestion popup.
                _read_input._session = PromptSession(  # type: ignore[attr-defined]
                    history=InMemoryHistory(),
                    completer=SlashCompleter(COMMANDS),
                    # prompt_toolkit styles the bottom toolbar `reverse` by
                    # default, which paints a solid bar across the terminal and
                    # swallows the colours in the text. The status line supplies
                    # its own, so clear the background entirely.
                    style=Style.from_dict(
                        {
                            "bottom-toolbar": "noreverse bg:default fg:default",
                            "bottom-toolbar.text": "noreverse bg:default",
                        }
                    ),
                )
            bindings = KeyBindings()

            # Not while the command menu is open: there it means "previous".
            @bindings.add("s-tab", filter=~has_completions)
            def _switch(event: Any) -> None:
                if on_shift_tab is not None:
                    on_shift_tab()
                    event.app.invalidate()

            # prompt_toolkit renders these itself, so they are raw escapes
            # rather than rich markup.
            return _read_input._session.prompt(  # type: ignore[attr-defined]
                ANSI(f"\x1b[1;91m{marker}\x1b[0m "),
                key_bindings=bindings,
                bottom_toolbar=(lambda: ANSI(status())) if status else None,
                placeholder=ANSI(f"\x1b[38;5;240m{placeholder}\x1b[0m")
                if placeholder
                else None,
            )
        except ImportError:
            pass
    console.print(f"[{BRAND}]{marker}[/{BRAND}] ", end="")
    return input()


class Session:
    def __init__(
        self,
        executor: Any,
        client: Any,
        model: str,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        mounts: list[tuple[str, str]] | None = None,
        local: bool = False,
        show_steps: bool = False,
        stream: bool = True,
        context_budget: int = DEFAULT_CONTEXT_BUDGET,
        fixed_budget: bool = True,
        max_total_tokens: int | None = None,
        provider: str | None = None,
        extras: dict[str, Any] | None = None,
        renderer: Renderer | None = None,
        store: SessionStore | None = None,
        history: list[dict[str, Any]] | None = None,
        scaffold_context: bool = True,
        snapshots: SnapshotStore | None = None,
        project: str | None = None,
        remember_model: bool = True,
    ):
        self._budget = context_budget
        # Set by the user, so switching model leaves it alone.
        self.fixed_budget = fixed_budget
        # Off with --base-url: that model id means nothing to the provider.
        self.remember_model = remember_model
        self.max_total_tokens = max_total_tokens
        # Project instructions and sub-agent wiring, built once by the CLI.
        self.extras = extras or {}
        # Tracked so /login and /provider can rebuild the client in place.
        self.provider = provider or default_provider()
        self.executor = executor
        self.client = client
        self.model = model
        self.max_iterations = max_iterations
        self.mounts = mounts or []
        self.local = local
        self.stream = stream
        self.console = Console()
        self.renderer = renderer or Renderer(self.console, show_steps=show_steps)
        # So a rejected key is explained in terms of the provider in use.
        self.renderer.provider = self.provider
        # Resumed sessions start with the previous conversation already loaded;
        # a fresh one starts empty.
        self.history: list[dict[str, Any]] | None = history or None
        self.store = store
        self.meter = ContextMeter(*((store.context if store else None) or ()))
        self._used: tuple[Any, int] = (None, 0)
        self.scaffold_context = scaffold_context
        self.snapshots = snapshots
        # Passed in rather than derived, so /sessions and --resume key off
        # the same directory. Only PermissionGate carries `root`, so in
        # sandbox mode deriving it fell back to the process cwd, which is
        # not necessarily --workdir.
        self.project = project
        self.total_tokens = 0
        self.cached_tokens = 0
        self.total_steps = 0
        self.turns = 0

    @property
    def context_budget(self) -> int:
        return min(self._budget, self.meter.ceiling or self._budget)

    def _size_for_model(self) -> None:
        """A new model takes more or less than the last one."""
        self.meter.ceiling = 0  # that was the last provider's plan
        if not self.fixed_budget:
            self._budget = context_budget(
                self.client, self.provider, self.model, remember=self.remember_model
            )

    def _status_bar(self) -> str:
        """The pinned line under the input: where, how isolated, what model."""
        if self.mounts:
            location = self.mounts[0][0]
        elif self.local:
            location = str(getattr(self.executor, "workdir", "."))
        else:
            location = getattr(self.executor, "workdir", "/workspace")
        location = str(location)
        if len(location) > 34:
            location = "..." + location[-31:]

        # Context left is the honest number here: it is what decides when old
        # turns get summarised.
        used = self._context_used()
        return status_bar(
            location=location,
            sandbox=sandbox_label(
                getattr(self.executor, "container", None),
                self.mounts,
                self.local,
                self._mode_name(),
            ),
            hint="shift+tab to switch mode" if self.policy is not None else "",
            model=self.model,
            context_left=context_percent(used, self.context_budget),
            context_detail=(
                f"{short_count(max(0, self.context_budget - used))} of "
                f"{short_count(self.context_budget)}"
            ),
            width=self.console.width,
        )

    def _context_used(self) -> int:
        if not self.history:
            return 0
        # Redrawn on every keypress, and this walks the whole conversation.
        key = (id(self.history), len(self.history), self.meter.actual, self.context_budget)
        if self._used[0] != key:
            self._used = (key, context_in_use(self.history, self.meter, self.context_budget))
        return self._used[1]

    # -- slash commands -----------------------------------------------------

    def _cmd_help(self, _args: list[str]) -> None:
        table = Table(show_header=False, box=None, padding=(0, 2))
        for name, description in COMMANDS.items():
            table.add_row(
                f"[{TOOL}]{name}[/{TOOL}]", f"[{MUTED}]{description}[/{MUTED}]"
            )
        self.console.print(table)
        self.console.print(
            f"[{MUTED}]Anything else is a task. The agent keeps its memory and its "
            f"files between turns.[/{MUTED}]\n"
        )

    def _cmd_compact(self, args: list[str]) -> None:
        """Summarise now, rather than when space runs out."""
        history = self.history or []
        before = self._context_used()
        limit = self.meter.allowance(self.context_budget)
        self.renderer.on_event("compacting", {})
        try:
            summary, spent = summarise(
                history, self.client, self.model, limit, focus=" ".join(args)
            )
        except KeyboardInterrupt:
            self.renderer.close()
            self.console.print(f"\n[{WARN}]interrupted; nothing changed[/{WARN}]\n")
            return
        except Exception as exc:  # noqa: BLE001 - every SDK raises its own types
            self.renderer.on_event("error", {"message": str(exc)})
            self.console.print(f"[{MUTED}]nothing was compacted[/{MUTED}]\n")
            return
        finally:
            self.renderer.close()
        self.total_tokens += getattr(spent, "total_tokens", 0) or 0
        if summary is None:
            self.console.print(
                f"[{MUTED}]nothing to compact: the conversation is already short[/{MUTED}]\n"
            )
            return
        self.history = [*history, summary]
        if self.store is not None:
            self.store.record_turn(self.history)
        after = self.meter.used(estimate_tokens(compacted_view(self.history)))
        self.renderer.on_event("compacted", {"before": before, "after": after})
        self.console.print()

    def _cmd_clear(self, _args: list[str]) -> None:
        self.history = None
        self.meter = ContextMeter(ceiling=self.meter.ceiling)
        if self.store is not None:
            # A new file: the old one counts how much of its conversation is saved,
            # so what came after a /clear was skipped until it had grown as long.
            self.store = SessionStore(
                project=self.store.project,
                model=self.model,
                provider=self.provider,
                enabled=self.store.enabled,
            )
        self.console.print(
            f"[{NOTE}]conversation cleared; files and container kept[/{NOTE}]\n"
        )

    def _cmd_files(self, _args: list[str]) -> None:
        try:
            result = self.executor.run_shell("ls -la")
        except SandboxError as exc:
            self.console.print(f"[red1]{exc}[/red1]\n")
            return
        self.console.print(
            f"[{OUTPUT}]{result.stdout.strip() or '(empty)'}[/{OUTPUT}]\n"
        )

    def _running(self) -> list[Any]:
        try:
            return [b for b in self.executor.list_background() if b.running]
        except (AttributeError, SandboxError):
            return []

    def _show_running(self) -> None:
        for b in self._running():
            # In a container it can only be reached from inside.
            where = f"  http://localhost:{b.port}" if b.port and self.local else ""
            self.console.print(
                Text.assemble(
                    (f"{glyph('bullet')} still running  ", OK), (printable(b.command), OUTPUT),
                    (where, TOOL), ("   /servers stop to end it", MUTED),
                )
            )

    def _cmd_servers(self, args: list[str]) -> None:
        running = self._running()
        if not running:
            self.console.print(f"[{MUTED}]nothing is running in the background[/{MUTED}]\n")
            return
        if args[:1] != ["stop"]:
            self._show_running()
            self.console.print()
            return
        for b in running:
            self.executor.stop_background(b.id)
            self.console.print(Text(f"stopped {printable(b.command)}", style=NOTE))
        self.console.print()

    def _cmd_cost(self, _args: list[str]) -> None:
        dot = glyph("dot")
        self.console.print(
            f"[{NOTE}]{self.turns} turns {dot} {self.total_steps} steps {dot} "
            f"{self.total_tokens:,} tokens{cached_note(self.cached_tokens)}[/{NOTE}]\n"
        )

    def _cmd_sandbox(self, _args: list[str]) -> None:
        # getattr, not attribute access: the executor may be a host executor or
        # a PermissionGate wrapping one, and neither has a container.
        container = getattr(self.executor, "container", None)
        if self.local or container is None:
            self.console.print(
                f"[{WARN}]no container {glyph('dash')} running directly on your "
                f"machine[/{WARN}]"
            )
            root = getattr(self.executor, "root", None) or getattr(
                self.executor, "workdir", "."
            )
            self.console.print(f"[{MUTED}]working in {root}[/{MUTED}]\n")
            return
        self.console.print(f"[{MUTED}]container {container}[/{MUTED}]")
        if self.mounts:
            for host, target in self.mounts:
                self.console.print(
                    f"[{NOTE}]{target}[/{NOTE}] [{MUTED}]{glyph('arrow')} {host} "
                    f"(persists)[/{MUTED}]"
                )
        else:
            self.console.print(
                f"[{WARN}]nothing mounted {glyph('dash')} files vanish when you "
                f"exit[/{WARN}]"
            )
        self.console.print()

    # -- account and model, without leaving the session ----------------------

    def _rebuild_client(self) -> bool:
        """Point the session at whatever provider is currently selected."""
        spec = get_provider(self.provider)
        api_key, _source = resolve_key(self.provider)
        if not api_key:
            self.console.print(
                f"[{WARN}]no key for {spec.label}[/{WARN}] "
                f"[{MUTED}]{glyph('dash')} run /login {spec.name}[/{MUTED}]\n"
            )
            return False
        self.client = make_client(
            api_key=api_key, base_url=spec.base_url, provider=self.provider
        )
        self.remember_model = True  # any --base-url has just been left behind
        self.renderer.provider = self.provider
        # The tool schemas are provider-specific: what Groq needs, Gemini
        # rejects. Switching provider mid-session has to re-narrow them, or the
        # next turn 400s on a schema built for the provider we just left.
        if "tools" in self.extras:
            extra = [
                t
                for t in self.extras["tools"]
                if t.get("function", {}).get("name") not in TOOL_NAMES
            ]
            self.extras["tools"] = [*tools_for(self.provider), *extra]
        self._size_for_model()
        return True

    def _cmd_login(self, args: list[str]) -> None:
        if login(self.console, args[0] if args else None, None) != 0:
            # Cancelled or refused: leave the provider and model as they were.
            self.console.print()
            return
        # Whichever provider was just saved becomes the one to use, so the very
        # next turn works without a restart.
        self.provider = default_provider()
        spec = get_provider(self.provider)
        self.model = preferred_model(self.provider)
        if self._rebuild_client():
            self.console.print(
                f"[{NOTE}]now using {spec.label} {glyph('dot')} {self.model}[/{NOTE}]\n"
            )

    def _cmd_logout(self, args: list[str]) -> None:
        logout(self.console, args[0] if args else None)
        previous, self.provider = self.provider, default_provider()
        if self.provider != previous:
            self.model = preferred_model(self.provider)
        self._rebuild_client()
        self.console.print()

    def _cmd_auth(self, _args: list[str]) -> None:
        auth_status(self.console)
        self.console.print()

    def _cmd_doctor(self, _args: list[str]) -> None:
        doctor(self.console)
        self.console.print()

    def _cmd_provider(self, args: list[str]) -> None:
        if not args:
            chosen = choose(
                self.console,
                "Which provider?",
                [
                    Choice(
                        spec.name,
                        spec.label,
                        # Say which ones are ready to use: switching to a
                        # provider with no key just bounces you back.
                        f"{preferred_model(spec.name)}"
                        if resolve_key(spec.name)[0]
                        else "no key yet",
                    )
                    for spec in map(get_provider, PROVIDERS)
                ],
                selected=self.provider,
            )
            if chosen is None:
                self.console.print()
                return
            args = [chosen]
        try:
            spec = get_provider(args[0])
        except AuthError as exc:
            self.console.print(f"[red1]{exc}[/red1]\n")
            return

        if interactive() and not resolve_key(spec.name)[0]:
            self.console.print(f"[{MUTED}]no key for {spec.label} yet[/{MUTED}]")
            self._cmd_login([spec.name])
            return

        previous, previous_model = self.provider, self.model
        self.provider, self.model = spec.name, preferred_model(spec.name)
        if not self._rebuild_client():
            self.provider, self.model = previous, previous_model
            return
        set_default_provider(spec.name)
        # The conversation carries over: switching model mid-task is the point,
        # and the transcript is provider-independent.
        self.console.print(
            f"[{NOTE}]switched to {spec.label} {glyph('dot')} {self.model}[/{NOTE}]\n"
        )

    def _cmd_model(self, args: list[str]) -> None:
        if not args:
            self._pick_model()
            return
        self._set_model(args[0])

    def _set_model(self, model: str) -> None:
        self.model = model
        if self.remember_model:
            set_preferred_model(self.provider, model)
        self._size_for_model()
        self.console.print(f"[{NOTE}]model set to {model}[/{NOTE}]\n")

    def _pick_model(self) -> None:
        self.console.print(f"[{MUTED}]currently {self.model}[/{MUTED}]")
        if not interactive():
            return
        chosen = choose_model(
            self.console, self.client, get_provider(self.provider), self.model
        )
        if chosen is None:
            self.console.print()
            return
        self._set_model(chosen)

    # -- sessions -----------------------------------------------------------

    def _project_root(self) -> str:
        if self.project:
            return self.project
        return str(
            getattr(self.executor, "root", None)
            or getattr(self.executor, "workdir", None)
            or Path.cwd()
        )

    def _cmd_sessions(self, _args: list[str]) -> None:
        """Pick a past conversation and carry on from it.

        A printed list still needs the id copied into a fresh `dietcode
        --resume`, which means leaving the session you are already in. Picking
        one here swaps the conversation in place.
        """
        rows = list_sessions(self._project_root())
        if not rows:
            self.console.print(
                f"[{MUTED}]no saved sessions for this project yet[/{MUTED}]\n"
            )
            return

        current = self.store.session_id if self.store else None
        if not interactive():
            self._print_sessions(rows, current)
            return

        chosen = choose(
            self.console,
            "Sessions in this project",
            [
                Choice(
                    meta.session_id,
                    meta.session_id,
                    f"{meta.turns} turn(s)  {meta.label}"
                    + ("   (this one)" if meta.session_id == current else ""),
                )
                for meta in rows
            ],
            selected=current,
        )
        if chosen is None:
            self.console.print()
            return
        if chosen == current:
            self.console.print(f"[{MUTED}]already in this session[/{MUTED}]\n")
            return
        self._resume(next(m for m in rows if m.session_id == chosen))

    def _print_sessions(self, rows: list[Any], current: str | None) -> None:
        table = Table(show_header=True, box=None, padding=(0, 2))
        table.add_column("session", style=NOTE)
        table.add_column("turns", style=MUTED, justify="right")
        table.add_column("model", style=MUTED)
        table.add_column("first prompt", style=OUTPUT)
        for meta in rows:
            marker = (
                f" [{BRAND}]{glyph('bullet')}[/{BRAND}]"
                if meta.session_id == current
                else ""
            )
            table.add_row(
                f"{meta.session_id}{marker}", str(meta.turns), meta.model, meta.label
            )
        self.console.print(table)
        self.console.print(
            f"[{MUTED}]resume one with [/{MUTED}][{TOOL}]dietcode --resume <id>[/{TOOL}]"
            f"[{MUTED}] {glyph('dot')} {glyph('bullet')} is this session[/{MUTED}]\n"
        )

    def _resume(self, meta: Any) -> None:
        """Swap this session's conversation for a saved one.

        The transcript being append-only is what makes this safe: the session
        being left is already written to disk, so switching loses nothing and
        switching back is another pick.
        """
        store, history = SessionStore.resuming(
            self._project_root(), meta, model=self.model, provider=self.provider
        )
        self.store, self.history = store, history
        self.meter = ContextMeter(*(store.context or ()), ceiling=self.meter.ceiling)
        self.console.print(
            f"[{NOTE}]resumed {meta.session_id}[/{NOTE}] "
            f"[{MUTED}]{glyph('dash')} {len(history)} messages[/{MUTED}]"
        )
        if meta.model and meta.model != self.model:
            # Worth saying out loud: the conversation came from elsewhere, but
            # the next turn runs on whatever is selected now.
            self.console.print(
                f"[{MUTED}]it ran on {meta.model}; this session stays on "
                f"{self.model}[/{MUTED}]"
            )
        if self.snapshots and self.snapshots.changes:
            # /undo reverts what this process changed, which is not the same
            # set as what the resumed conversation describes.
            self.console.print(
                f"[{MUTED}]/undo still covers the {len(self.snapshots.changes)} "
                f"file change(s) made in this run[/{MUTED}]"
            )
        self.console.print()

    def _cmd_fork(self, _args: list[str]) -> None:
        """Branch here, so the current conversation can be taken two ways."""
        if self.store is None:
            self.console.print(
                f"[{WARN}]this session is not being saved, so there is nothing to "
                f"fork[/{WARN}]\n"
            )
            return
        if not self.history:
            self.console.print(f"[{MUTED}]nothing to fork yet[/{MUTED}]\n")
            return

        new_id = fork(describe(self.store.path))
        self.console.print(
            f"[{NOTE}]forked to {new_id}[/{NOTE}] "
            f"[{MUTED}]{glyph('dash')} this session carries on unchanged; open the "
            f"branch with `dietcode --resume {new_id}`[/{MUTED}]\n"
        )

    # -- how much it may do without asking ----------------------------------

    @property
    def policy(self) -> Any:
        """The gate's policy, if this session has a gate at all."""
        return getattr(self.executor, "policy", None)

    def _mode_name(self) -> str:
        if self.policy is None:
            return Mode.MANUAL.value
        return "never" if self.policy.yes_to_everything else self.policy.mode.value

    def _next_mode(self) -> None:
        if self.policy is not None:
            self.policy.next_mode()

    def _offer_plan(self) -> bool:
        """After a plan: carry it out, and how? True once a mode is chosen."""
        chosen = choose(
            self.console,
            "Carry out this plan?",
            [
                Choice("auto", "Yes, in auto mode", MODE_HELP[Mode.AUTO]),
                Choice("accept-edits", "Yes, accept edits", "still asks before commands"),
                Choice("manual", "Yes, ask me each time", MODE_HELP[Mode.MANUAL]),
                Choice("", "No, keep planning", "then type what to change"),
            ],
        )
        if not chosen:
            self.console.print(
                f"[{MUTED}]still in plan mode {glyph('dash')} say what to change, or "
                f"shift+tab to leave it[/{MUTED}]\n"
            )
            return False
        self.policy.set_mode(chosen)
        self.console.print()
        return True

    def _cmd_mode(self, args: list[str]) -> None:
        policy = self.policy
        if policy is None:
            self.console.print(
                f"[{MUTED}]this session has no permission gate, so there is no "
                f"mode to set[/{MUTED}]\n"
            )
            return

        if args:
            try:
                chosen: Any = Mode(args[0])
            except ValueError:
                names = ", ".join(m.value for m in Mode)
                self.console.print(f"[red1]unknown mode {args[0]!r}[/red1] [{MUTED}]{names}[/{MUTED}]\n")
                return
        else:
            chosen = choose(
                self.console,
                "How much should it do before asking?",
                [Choice(m.value, MODE_LABEL[m], MODE_HELP[m]) for m in Mode],
                selected=str(policy.mode),
            )
            if chosen is None:
                self.console.print()
                return
            chosen = Mode(chosen)

        policy.set_mode(chosen)
        self.console.print(
            f"[{NOTE}]{MODE_LABEL[chosen]}[/{NOTE}] [{MUTED}]{glyph('dash')} "
            f"{MODE_HELP[chosen]}[/{MUTED}]"
        )
        if chosen in (Mode.ACCEPT_EDITS, Mode.AUTO):
            self.console.print(
                f"[{MUTED}]/undo puts back files it edits or deletes, but not what "
                f"commands change."
                f"[/{MUTED}]"
            )
        self.console.print()

    # -- undo ---------------------------------------------------------------

    def _cmd_changes(self, _args: list[str]) -> None:
        changes = self.snapshots.changes if self.snapshots else []
        if not changes:
            self.console.print(
                f"[{MUTED}]nothing changed by a file tool this session[/{MUTED}]\n"
            )
            return
        table = Table(show_header=False, box=None, padding=(0, 2))
        for change in changes:
            table.add_row(f"[{MUTED}]{change.index}[/{MUTED}]", f"[{OUTPUT}]{change.label}[/{OUTPUT}]")
        self.console.print(table)
        self.console.print(
            f"[{MUTED}]{glyph('dash')} shell commands are not tracked; /undo covers "
            f"file tools only[/{MUTED}]\n"
        )

    def _cmd_undo(self, args: list[str]) -> None:
        if self.snapshots is None or not self.snapshots.changes:
            self.console.print(f"[{MUTED}]nothing to undo[/{MUTED}]\n")
            return

        everything = bool(args) and args[0] in ("all", "*")
        lines = (
            self.snapshots.undo_all(self.executor)
            if everything
            else self.snapshots.undo_last(self.executor)
        )
        for line in lines:
            marker = glyph("tick") if line.startswith(("restored", "removed")) else glyph("cross")
            style = OK if line.startswith(("restored", "removed")) else WARN
            self.console.print(f"[{style}]{marker}[/{style}] [{OUTPUT}]{line}[/{OUTPUT}]")
        # The conversation still says the edit happened, and that is correct --
        # it did. Undo changes the files, not the history.
        self.console.print(
            f"[{MUTED}]{glyph('dash')} the agent still remembers making the change; "
            f"tell it what you reverted[/{MUTED}]\n"
        )

    def handle_command(self, text: str) -> bool:
        """Returns False when the session should end."""
        parts = text.strip().split()
        command, args = parts[0].lower(), parts[1:]
        if command in ("/exit", "/quit", "/q"):
            return False
        handlers = {
            "/help": self._cmd_help,
            "/?": self._cmd_help,
            "/login": self._cmd_login,
            "/logout": self._cmd_logout,
            "/auth": self._cmd_auth,
            "/status": self._cmd_auth,
            "/provider": self._cmd_provider,
            "/model": self._cmd_model,
            "/doctor": self._cmd_doctor,
            "/sessions": self._cmd_sessions,
            "/fork": self._cmd_fork,
            "/mode": self._cmd_mode,
            "/undo": self._cmd_undo,
            "/changes": self._cmd_changes,
            "/compact": self._cmd_compact,
            "/clear": self._cmd_clear,
            "/files": self._cmd_files,
            "/servers": self._cmd_servers,
            "/cost": self._cmd_cost,
            "/sandbox": self._cmd_sandbox,
        }
        handler = handlers.get(command)
        if handler is None:
            self.console.print(
                f"[red1]unknown command {command}[/red1] "
                f"[{MUTED}]{glyph('dash')} /help for the list[/{MUTED}]\n"
            )
        else:
            handler(args)
        return True

    # -- main loop ----------------------------------------------------------

    def _scaffold_context(self) -> None:
        """On the very first prompt, give a project with no instructions file one.

        Deliberately on the first prompt rather than at launch: opening dietcode
        to ask a question should not leave a file behind in someone's repo.
        """
        if self.turns or not self.scaffold_context:
            return
        created = ensure_project_context(self._project_root())
        if created:
            self.console.print(
                f"[{NOTE}]created {created}[/{NOTE}] "
                f"[{MUTED}]{glyph('dash')} standing instructions for this project; "
                f"fill it in and every session picks it up[/{MUTED}]\n"
            )

    def run_turn(self, task: str) -> None:
        self._scaffold_context()
        status = self._run_loop(task)
        while (
            status == "max_iterations_reached"
            and interactive()
            and confirm(self.console, f"Used all {self.max_iterations} steps. Keep going?")
        ):
            # No new message: the request being worked on has to stay the latest
            # one, because that is the one trimming never drops.
            status = self._run_loop(None)
        # Only a finished plan: in plan mode a question is answered in plain
        # text, which ends as "stopped", and there is nothing to approve.
        if (
            status == "complete"
            and self.policy is not None
            and self.policy.read_only
            and interactive()
            and self._offer_plan()
        ):
            self.run_turn("I approve the plan. Carry it out now.")

    def _progress(self, messages: list[dict[str, Any]]) -> None:
        self.history = list(messages)
        if self.store is not None:
            self.store.record_turn(self.history)

    def _run_loop(self, task: str | None) -> str | None:
        """One agent_loop call, recorded. Returns its status, or None if interrupted."""
        started = time.monotonic()
        judge = getattr(self.executor, "judge", None)
        if judge is not None:
            judge.prepare(self.client, self.model, self.history, task)
        extras = dict(self.extras)
        if self.policy is not None and self.policy.read_only:
            extras.pop("verify_command", None)  # a plan changes nothing to verify
        try:
            result = agent_loop(
                task,
                self.executor,
                client=self.client,
                model=self.model,
                max_iterations=self.max_iterations,
                stream=self.stream,
                context_budget=self.context_budget,
                max_total_tokens=self.max_total_tokens,
                meter=self.meter,
                history=self.history,
                on_event=self.renderer.on_event,
                on_progress=self._progress,
                **extras,
            )
        except KeyboardInterrupt:
            # What was done stays, in the conversation as on the disk: the loop has
            # handed over a version with every call answered.
            self.renderer.close()
            # A reply typed during the stopped turn was about that turn.
            getattr(self.executor, "take_replies", list)()
            self.turns += 1
            if self.store is not None:
                self.store.record_turn(
                    self.history or [],
                    status="interrupted",
                    model=self.model,
                    context=[self.meter.sent, self.meter.actual],
                )
            self.console.print(
                f"\n[{WARN}]interrupted[/{WARN}] [{MUTED}]{glyph('dash')} "
                f"what it did so far is kept; say `carry on` to continue[/{MUTED}]\n"
            )
            return None
        finally:
            self.renderer.close()

        self.history = result.messages
        self.total_tokens += result.usage.get("total_tokens", 0)
        self.cached_tokens += result.usage.get("cached_tokens", 0)
        if judge is not None:
            self.total_tokens += judge.take_tokens()
        self.total_steps += result.steps
        if task is not None:
            self.turns += 1
        if self.store is not None:
            self.store.record_turn(
                result.messages,
                status=result.status,
                steps=result.steps,
                tokens=result.usage.get("total_tokens", 0),
                model=self.model,
                context=[self.meter.sent, self.meter.actual],
            )
        turn_footer(self.console, result, time.monotonic() - started)
        self._show_running()
        return result.status

    def run(self) -> int:
        banner(
            self.console,
            self.model,
            str(getattr(self.executor, "container", None) or getattr(self.executor, "root", ".")),
            self.mounts,
            self.local,
            self._mode_name(),
        )

        while True:
            input_rule(self.console)
            try:
                text = _read_input(
                    self.console,
                    status=self._status_bar,
                    on_shift_tab=self._next_mode,
                    # Only on the first, empty prompt -- a suggestion after the
                    # conversation has started is noise.
                    placeholder=PLACEHOLDERS[0] if self.turns == 0 else None,
                )
            except (EOFError, KeyboardInterrupt):
                self.console.print()
                break

            text = text.strip()
            if not text:
                continue
            if text.startswith("/"):
                if not self.handle_command(text):
                    break
                continue

            self.run_turn(text)

        if self.turns:
            self.console.print(
                f"[{MUTED}]{self.turns} turns {glyph('dot')} {self.total_tokens:,} "
                f"tokens this session[/{MUTED}]"
            )
        if self.mounts:
            for host, _target in self.mounts:
                self.console.print(f"[{NOTE}]your files are in {host}[/{NOTE}]")
        elif not self.local:
            self.console.print(
                f"[{WARN}]files from this session were discarded with the "
                f"container[/{WARN}]"
            )
        return 0
