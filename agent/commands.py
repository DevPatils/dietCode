"""The `dietcode login` / `logout` / `auth` subcommands.

Kept apart from cli.py because these are the only commands that run without a
sandbox, a model, or a task -- mixing them into the agent entrypoint made both
harder to read.
"""

from __future__ import annotations

import sys

from rich.console import Console
from rich.table import Table

from .auth import (
    PROVIDERS,
    AuthError,
    clean_key,
    credential_status,
    default_provider,
    delete_key,
    get_provider,
    mask,
    resolve_key,
    set_default_provider,
    store_key,
)
from .prompts import Choice, ask_secret, choose, interactive
from .providers import make_transport
from .ui import BRAND, DETAIL, FAIL, MUTED, NOTE, OK, TOOL, WARN, glyph

# Long enough for a slow connection, short enough not to look like a hang.
KEY_CHECK_TIMEOUT = 15.0
MAX_KEY_ATTEMPTS = 3


def check_key(provider: str, api_key: str) -> bool | None:
    """True if the provider accepts the key, False if it refuses it.

    None when there was no clear answer: offline, a server error, or a key
    that works but may not list models. Only a clear refusal counts as one,
    because turning away a good key is worse than saving a doubtful one.
    """
    try:
        make_transport(provider, api_key, timeout=KEY_CHECK_TIMEOUT).check_key()
        return True
    except Exception as exc:  # noqa: BLE001 - every SDK raises its own types
        text = str(exc).lower()
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if "insufficient permissions" in text or "missing scopes" in text:
            return None  # a restricted OpenAI key: real, just not allowed to list
        # Gemini reports a bad key as a 400, not a 401.
        if status == 401 or (status == 400 and "api key not valid" in text):
            return False
        return None


def login(
    console: Console, provider: str | None, api_key: str | None, check: bool = True
) -> int:
    """Save an API key for a provider, once the provider has accepted it."""
    if provider is None:
        provider = choose(
            console,
            "Which provider?",
            [
                Choice(spec.name, spec.label, f"free tier {glyph('dot')} {spec.signup_url}"
                       if spec.name in ("groq", "gemini") else spec.signup_url)
                for spec in PROVIDERS.values()
            ],
        )
        if provider is None:
            # Also the path a piped run takes: there is nobody to ask, so say
            # which flag would have answered the question.
            console.print(
                f"[{MUTED}]cancelled[/{MUTED}] "
                f"[{MUTED}]{glyph('dash')} or name one: "
                f"dietcode login --provider {'|'.join(PROVIDERS)}[/{MUTED}]"
            )
            return 130

    try:
        spec = get_provider(provider)
    except AuthError as exc:
        console.print(f"[{FAIL}] {exc} [/{FAIL}]")
        return 2

    # Only a typed key can be typed again; a flag or a pipe gets one try.
    attempts = MAX_KEY_ATTEMPTS if check and not api_key and interactive() else 1

    if not api_key:
        console.print(
            f"[{MUTED}]Get a key at {spec.signup_url} "
            f"{glyph('dot')} input is hidden[/{MUTED}]"
        )
        api_key = ask_secret(f"{spec.label} API key")

    accepted: bool | None = None
    while True:
        api_key = clean_key(api_key or "")
        if not api_key:
            console.print(f"[{WARN}]no key entered, nothing saved[/{WARN}]")
            return 1

        # A wrong-provider paste is a common slip; say so, but do not refuse
        # on the prefix alone -- key formats change.
        if spec.key_hint and not api_key.startswith(spec.key_hint):
            console.print(
                f"[{WARN}]note: {spec.label} keys usually start with "
                f"{spec.key_hint!r}[/{WARN}]"
            )

        if not check:
            break
        console.print(
            f"[{MUTED}]checking the key with {spec.label}{glyph('ellipsis')}[/{MUTED}]"
        )
        accepted = check_key(spec.name, api_key)
        if accepted is not False:
            break

        attempts -= 1
        console.print(
            f"[{FAIL}] {glyph('cross')} {spec.label} rejected this key [/{FAIL}] "
            f"[{MUTED}]nothing saved[/{MUTED}]"
        )
        if attempts <= 0:
            console.print(f"[{MUTED}]make a new one at {spec.signup_url}[/{MUTED}]")
            if spec.name == "openai":
                console.print(
                    f"[{MUTED}]is it for another service, used with --base-url? "
                    f"save it with: dietcode login openai --no-check[/{MUTED}]"
                )
            return 1
        api_key = ask_secret(f"{spec.label} API key, try again")

    try:
        where = store_key(spec.name, api_key)
    except AuthError as exc:
        console.print(f"[{FAIL}] {exc} [/{FAIL}]")
        return 2

    set_default_provider(spec.name)
    console.print(
        f"[{OK}]{glyph('tick')}[/{OK}] saved {spec.label} key "
        f"[{MUTED}]({mask(api_key)}) to {where}[/{MUTED}]"
    )
    if check and accepted is None:
        console.print(
            f"[{WARN}]could not check it with {spec.label}, so it may not work"
            f"[/{WARN}]"
        )
    # An env var wins over the login just saved, so say so now rather than let
    # the next run use a different key from the one that was typed.
    in_use, source = resolve_key(spec.name)
    if source.startswith("$") and in_use != api_key:
        console.print(
            f"[{WARN}]{source} is also set and will be used instead of this key"
            f"[/{WARN}]"
        )
    console.print(f"[{MUTED}]default model: {spec.default_model}[/{MUTED}]")
    return 0


def logout(console: Console, provider: str | None) -> int:
    """Forget stored keys."""
    targets = [provider] if provider else list(PROVIDERS)
    removed = []
    for name in targets:
        try:
            get_provider(name)
        except AuthError as exc:
            console.print(f"[{FAIL}] {exc} [/{FAIL}]")
            return 2
        if delete_key(name):
            removed.append(name)

    if not removed:
        console.print(f"[{MUTED}]nothing stored to remove[/{MUTED}]")
        return 0

    console.print(f"[{OK}]{glyph('tick')}[/{OK}] removed: {', '.join(removed)}")
    # An env var outlives logout, and silently keeps you logged in.
    for name in removed:
        key, source = resolve_key(name)
        if key and source.startswith("$"):
            console.print(
                f"[{WARN}]{name} is still authenticated via {source}[/{WARN}]"
            )
    return 0


def doctor(console: Console) -> int:
    """Check everything a fresh install needs, and say how to fix what is missing.

    Worth its weight: almost every "it doesn't work" on someone else's laptop is
    one of these four things, and none of them produce an obvious error on their
    own.
    """
    import shutil
    import subprocess

    from . import __version__

    ok = True

    def report(good: bool, label: str, detail: str, fix: str = "") -> None:
        nonlocal ok
        mark = f"[{OK}]{glyph('tick')}[/{OK}]" if good else f"[{FAIL}] {glyph('cross')} [/{FAIL}]"
        console.print(f"{mark} [{TOOL}]{label:<12}[/{TOOL}] [{MUTED}]{detail}[/{MUTED}]")
        if not good:
            ok = False
            if fix:
                console.print(f"     [{NOTE}]{fix}[/{NOTE}]")

    console.print(f"[{BRAND}]dietcode {__version__}[/{BRAND}]\n")

    version = sys.version_info
    report(
        version >= (3, 11),
        "python",
        f"{version.major}.{version.minor}.{version.micro}",
        "dietcode needs Python 3.11 or newer",
    )

    # The command being on PATH is the single most common first-run problem,
    # and the error it produces ("not recognized") never mentions Python.
    on_path = shutil.which("dietcode")
    report(
        on_path is not None,
        "on PATH",
        on_path or "dietcode is not on PATH",
        "install with `pipx install dietcode`, which handles PATH for you",
    )

    docker = shutil.which("docker")
    if docker is None:
        # Not a failure: Docker is only needed for --sandbox, so reporting it
        # as broken would send people chasing an install they do not need.
        report(
            True,
            "docker",
            "not installed",
            "optional -- only needed for `dietcode --sandbox`",
        )
    else:
        try:
            proc = subprocess.run(
                [docker, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                timeout=20,
            )
            running = proc.returncode == 0
            detail = (
                proc.stdout.decode(errors="replace").strip() if running else "installed, not running"
            )
        except (subprocess.SubprocessError, OSError):
            running, detail = False, "installed, not responding"
        report(
            running,
            "docker",
            detail,
            "only needed for --sandbox; start Docker Desktop if you want it",
        )

    configured = [spec.name for spec, masked, _ in credential_status() if masked]
    report(
        bool(configured),
        "credentials",
        ", ".join(configured) if configured else "none",
        "run `dietcode login`",
    )

    console.print()
    if ok:
        console.print(f"[{OK}]{glyph('tick')} ready[/{OK}] [{MUTED}]try: dietcode[/{MUTED}]")
        return 0
    console.print(f"[{WARN}]fix the items above, then run `dietcode doctor` again[/{WARN}]")
    return 1


def auth_status(console: Console) -> int:
    """Show which providers are usable and where each key comes from."""
    table = Table(show_header=True, box=None, padding=(0, 2))
    table.add_column("provider", style=NOTE)
    table.add_column("key", style=MUTED)
    table.add_column("source", style=MUTED)
    table.add_column("default model", style=DETAIL)

    current = default_provider()
    any_key = False
    for spec, masked, source in credential_status():
        any_key = any_key or masked is not None
        marker = f" [{BRAND}]{glyph('bullet')}[/{BRAND}]" if spec.name == current else ""
        table.add_row(
            f"{spec.name}{marker}",
            masked or f"[{MUTED}]—[/{MUTED}]",
            source,
            spec.default_model,
        )

    console.print(table)
    if not any_key:
        console.print(
            f"\n[{WARN}]No credentials.[/{WARN}] "
            f"[{MUTED}]Run [/{MUTED}][{TOOL}]dietcode login[/{TOOL}]"
            f"[{MUTED}] to save one.[/{MUTED}]"
        )
        return 1
    console.print(
        f"\n[{MUTED}]{glyph('bullet')} marks the provider used by default "
        f"{glyph('dot')} override with --provider[/{MUTED}]"
    )
    return 0
