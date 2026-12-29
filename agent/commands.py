"""The `dietcode login` / `logout` / `auth` subcommands.

Kept apart from cli.py because these are the only commands that run without a
sandbox, a model, or a task -- mixing them into the agent entrypoint made both
harder to read.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from typing import Any
from urllib.parse import urlsplit

from rich.console import Console
from rich.table import Table

from .auth import (
    PROVIDERS,
    AuthError,
    Provider,
    clean_address,
    clean_key,
    credential_status,
    default_provider,
    delete_key,
    detect_provider,
    get_provider,
    known_service,
    mask,
    preferred_model,
    resolve_key,
    set_default_provider,
    set_other_service,
    set_preferred_model,
    store_key,
)
from .models import list_models, rank_models
from .prompts import Choice, ask_secret, ask_text, choose, confirm, interactive
from .providers import make_transport
from .ui import BRAND, DETAIL, FAIL, MUTED, NOTE, OK, TOOL, WARN, glyph

# Long enough for a slow connection, short enough not to look like a hang.
KEY_CHECK_TIMEOUT = 15.0
MAX_KEY_ATTEMPTS = 3


def check_key(provider: str, api_key: str, address: str | None = None) -> bool | None:
    """True if the provider accepts the key, False if it refuses it.

    None when there was no clear answer: offline, a server error, or a key
    that works but may not list models. Only a clear refusal counts as one,
    because turning away a good key is worse than saving a doubtful one.
    """
    try:
        make_transport(
            provider, api_key, base_url=address, timeout=KEY_CHECK_TIMEOUT
        ).check_key()
        return True
    except Exception as exc:  # noqa: BLE001 - every SDK raises its own types
        text = str(exc).lower()
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if "insufficient permissions" in text or "missing scopes" in text:
            return None  # a restricted OpenAI key: real, just not allowed to list
        # Gemini and xAI report a bad key as a 400, not a 401.
        if status == 401 or (
            status == 400 and ("api key not valid" in text or "incorrect api key" in text)
        ):
            return False
        return None


def choose_model(console: Console, client: Any, spec: Provider, current: str) -> str | None:
    """Pick from what this provider actually serves. None if cancelled.

    Typing a model id blind is how you find out about a 404 three seconds into
    a run; the list comes from the provider, so anything on it works.
    """
    console.print(
        f"[{MUTED}]asking {spec.label} which models it offers{glyph('ellipsis')}[/{MUTED}]"
    )
    available, error = list_models(client, spec.name)
    if not available:  # a service this file knows no models for
        console.print(f"[{WARN}]it did not give a list of models[/{WARN}]")
        return ask_text("Type the model name") or None
    if error:
        console.print(
            f"[{WARN}]could not reach the model list[/{WARN}] "
            f"[{MUTED}]{glyph('dash')} showing known-good ids[/{MUTED}]"
        )
    return choose(
        console,
        f"{spec.label} model",
        [
            Choice(name, name, "default" if name == spec.default_model else "")
            for name in rank_models(available, spec.default_model)
        ],
        selected=current,
    )


def _ask_whose_key(console: Console) -> str | None:
    """The key's format does not say, so the user has to."""
    provider = choose(
        console,
        "Which provider is this key for?",
        [
            Choice(spec.name, spec.label, spec.signup_url or "you give its web address")
            for spec in PROVIDERS.values()
        ],
    )
    if provider is None:
        # Also the path a piped run takes: there is nobody to ask, so say what
        # would have answered the question.
        console.print(
            f"[{MUTED}]nothing saved {glyph('dash')} or name one: "
            f"dietcode login {'|'.join(PROVIDERS)}[/{MUTED}]"
        )
    return provider


def _ask_address(console: Console, api_key: str) -> str | None:
    """Where to send a key for a service dietcode has no entry for."""
    known = known_service(api_key)
    if known:
        return known[1]
    console.print(
        f"[{MUTED}]Its API address is in its docs, often called the base URL "
        f"or OpenAI-compatible endpoint.[/{MUTED}]"
    )
    address = clean_address(ask_text("API address, e.g. https://api.deepseek.com/v1"))
    if address is None:
        console.print(f"[{WARN}]no usable address, nothing saved[/{WARN}]")
    return address


def login(
    console: Console, provider: str | None, api_key: str | None, check: bool = True
) -> int:
    """Save an API key, once its provider has accepted it, and pick a model.

    With no provider named, the key itself usually says whose it is.
    """
    named = provider
    if named is not None:
        try:
            get_provider(named)
        except AuthError as exc:
            console.print(f"[{FAIL}] {exc} [/{FAIL}]")
            return 2

    # Only a typed key can be typed again; a flag or a pipe gets one try.
    attempts = MAX_KEY_ATTEMPTS if check and not api_key and interactive() else 1

    if not api_key:
        if named == "other":
            api_key = ask_secret("API key (hidden as you paste)")
        elif named:
            console.print(
                f"[{MUTED}]Get a key at {PROVIDERS[named].signup_url} "
                f"{glyph('dot')} input is hidden[/{MUTED}]"
            )
            api_key = ask_secret(f"{PROVIDERS[named].label} API key")
        else:
            console.print(
                f"[{MUTED}]Paste any AI provider's key and dietcode works out the "
                f"rest. No key yet? Get one from:[/{MUTED}]"
            )
            for each in PROVIDERS.values():
                if not each.signup_url:
                    continue
                free = " (free tier)" if each.name in ("groq", "gemini") else ""
                console.print(
                    f"  [{NOTE}]{each.label:<18}[/{NOTE}] [{MUTED}]{each.signup_url}{free}[/{MUTED}]"
                )
            console.print(
                f"  [{NOTE}]{'Others too':<18}[/{NOTE}] "
                f"[{MUTED}]OpenRouter, xAI, DeepSeek, Mistral, ...[/{MUTED}]"
            )
            api_key = ask_secret("API key (hidden as you paste)")

    accepted: bool | None = None
    while True:
        api_key = clean_key(api_key or "")
        if not api_key:
            console.print(f"[{WARN}]no key entered, nothing saved[/{WARN}]")
            return 1

        detected = detect_provider(api_key)
        service = known_service(api_key)
        theirs = service[0] if service else PROVIDERS[detected].label if detected else ""
        if named is None:
            provider = detected or _ask_whose_key(console)
            if provider is None:
                return 130
            if detected:
                console.print(f"[{MUTED}]recognised: {theirs} key[/{MUTED}]")
        elif check and detected and detected != named:
            # Checking it would hand one company's key to another, so ask first.
            console.print(
                f"[{WARN}]this looks like a key for {theirs}, "
                f"not {PROVIDERS[named].label}[/{WARN}]"
            )
            if not interactive():
                console.print(
                    f"[{MUTED}]nothing saved {glyph('dash')} use: "
                    f"dietcode login {detected}[/{MUTED}]"
                )
                return 1
            if confirm(console, f"Save it as {theirs} instead?"):
                provider = named = detected
        spec = PROVIDERS[provider]
        address: str | None = None
        if provider == "other":
            address = _ask_address(console, api_key)
            if address is None:
                return 1
            spec = replace(spec, base_url=address, label=theirs or urlsplit(address).netloc)

        # Say so, but do not refuse on the prefix alone -- key formats change.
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
        # Only "other" has an address of its own to pass along.
        accepted = check_key(spec.name, api_key, *([address] if address else []))
        if accepted is not False:
            break

        attempts -= 1
        console.print(
            f"[{FAIL}] {glyph('cross')} {spec.label} rejected this key [/{FAIL}] "
            f"[{MUTED}]nothing saved[/{MUTED}]"
        )
        if attempts <= 0:
            where = spec.signup_url or f"the {spec.label} website"
            console.print(f"[{MUTED}]make a new one at {where}[/{MUTED}]")
            if spec.name == "openai":
                console.print(
                    f"[{MUTED}]is it for another service, used with --base-url? "
                    f"save it with: dietcode login openai --no-check[/{MUTED}]"
                )
            return 1
        api_key = ask_secret("API key, try again")

    # Picked before anything is saved: a service with no default model cannot be
    # used without one, so leaving here must leave nothing half set up.
    moved = address is not None and address != get_provider("other").base_url
    model = "" if moved else preferred_model(spec.name)
    picked = None
    if interactive() and check:
        client = make_transport(
            spec.name, api_key, base_url=address, timeout=KEY_CHECK_TIMEOUT
        )
        picked = choose_model(console, client, spec, model)
    elif not model:
        picked = ask_text("Type the model name")
    model = picked or model
    if not model:
        console.print(f"[{WARN}]no model chosen, nothing saved[/{WARN}]")
        return 1

    try:
        where = store_key(spec.name, api_key)
    except AuthError as exc:
        console.print(f"[{FAIL}] {exc} [/{FAIL}]")
        return 2

    set_default_provider(spec.name)
    if address:
        set_other_service(address, model)
    elif picked:
        set_preferred_model(spec.name, model)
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
    console.print(
        f"[{MUTED}]model: {model} {glyph('dot')} change it any time with /model[/{MUTED}]"
    )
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
    table.add_column("model", style=DETAIL)

    current = default_provider()
    any_key = False
    for spec, masked, source in credential_status():
        any_key = any_key or masked is not None
        marker = f" [{BRAND}]{glyph('bullet')}[/{BRAND}]" if spec.name == current else ""
        table.add_row(
            f"{spec.name}{marker}",
            masked or f"[{MUTED}]—[/{MUTED}]",
            source,
            preferred_model(spec.name),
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
