"""Suite-wide guards.

The loop tests drive a scripted fake client, so nothing here should ever reach
a provider. That was true by convention until a test called `main()`, which
loads .env, found the developer's real key, and spent tokens on a live request.
Convention is not a guard, so this makes it fail loudly instead.
"""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture(autouse=True)
def own_settings(monkeypatch, tmp_path_factory):
    """Never read or write the developer's own ~/.dietcode settings.

    /model and /provider save what they are given, so a test that merely runs
    one would otherwise change which model the developer's next session uses.
    """
    from agent import auth

    home = tmp_path_factory.mktemp("dietcode-home")
    monkeypatch.setattr(auth, "CONFIG_DIR", home)
    monkeypatch.setattr(auth, "CREDENTIALS_FILE", home / "credentials.json")
    monkeypatch.setattr(auth, "CONFIG_FILE", home / "config.json")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any real HTTP request fails the test that made it.

    Only the HTTP libraries the SDKs use are blocked. The Docker tests talk to
    the daemon over requests and a local socket, and must still work.

    Both of them: newer openai, anthropic and google-genai releases moved from
    httpx to httpx2, and with only the first blocked their requests went out.
    """

    def blocked(self, request, *args, **kwargs):
        raise RuntimeError(
            f"test tried to reach {request.url} -- use the fake client, and check "
            "that .env is not being loaded"
        )

    for name in ("httpx", "httpx2"):
        try:
            library = importlib.import_module(name)
        except ImportError:
            continue
        monkeypatch.setattr(library.Client, "send", blocked)
        monkeypatch.setattr(library.AsyncClient, "send", blocked)
