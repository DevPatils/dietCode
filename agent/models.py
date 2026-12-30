"""Which models a provider will actually accept.

Any OpenAI-compatible endpoint exposes /v1/models, so the same call works for
all three providers -- but each returns a different mix, including embedding,
audio and vision-only ids that will 400 the moment the loop sends them a tool
schema. Filtering here is what makes "pick any of the three providers and it
just works" true: the picker only ever offers ids that can run the agent.

The listing is advisory. A model id the user types is still passed through,
because provider catalogues change faster than this file does.
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

from . import auth

# Substrings that mark an id as something the agentic loop cannot drive. Every
# one of these has been seen in a real /models response from groq, gemini or
# openai.
_NOT_CHAT = (
    "embed",       # embeddings: no chat completions endpoint at all
    "whisper",     # speech to text
    "tts",         # text to speech
    "orpheus",     # text to speech, on groq
    "audio",
    "guard",       # llama-guard / prompt-guard: classifiers, no tool calling
    "moderation",
    "image",
    "dall-e",
    "sora",
    "veo",
    "imagen",
    "rerank",
    "aqa",
    "-vision",
    "codex",       # responses-API only
    "realtime",
    "transcribe",
    "instruct",    # completions-style, not chat
    "davinci",
    "babbage",
)

# Shown when the network call fails -- offline, rate limited, or a provider
# that does not implement /models. Better a short known-good list than an empty
# picker.
FALLBACK_MODELS: dict[str, tuple[str, ...]] = {
    "groq": (
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ),
    "gemini": (
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
        "gemini-2.5-pro",
    ),
    "openai": (
        "gpt-4.1-mini",
        "gpt-4.1",
        "gpt-4o-mini",
        "gpt-4o",
    ),
    "anthropic": (
        "claude-sonnet-5",
        "claude-opus-5",
        "claude-haiku-4-5-20251001",
        "claude-fable-5",
    ),
    "vercel": (
        "anthropic/claude-sonnet-5.6",
        "anthropic/claude-haiku-5.5",
        "openai/gpt-5.4-mini",
        "google/gemini-3.5-flash",
        "openai/gpt-oss-120b",
    ),
}


def is_chat_model(model_id: str) -> bool:
    low = model_id.lower()
    return not any(marker in low for marker in _NOT_CHAT)


def _normalize(model_id: str) -> str:
    """Gemini prefixes every id with 'models/'; its chat endpoint accepts both,
    but showing the prefix in a picker and then in the status bar is noise."""
    return model_id.removeprefix("models/")


def list_models(client: Any, provider: str) -> tuple[list[str], str | None]:
    """(model ids, error). Never raises -- a picker must always have options."""
    try:
        if hasattr(client, "list_models"):
            # A transport knows its own SDK's listing call; only it does.
            raw = [_normalize(m) for m in client.list_models()]
        else:
            response = client.models.list()
            raw = [
                _normalize(str(getattr(item, "id", "") or ""))
                for item in getattr(response, "data", None) or response
            ]
    except Exception as exc:  # noqa: BLE001 - any failure falls back to the list
        return list(FALLBACK_MODELS.get(provider, ())), str(exc)

    usable = sorted({m for m in raw if m and is_chat_model(m)})
    if not usable:
        return list(FALLBACK_MODELS.get(provider, ())), "provider listed no chat models"
    return usable, None


def rank_models(models: list[str], preferred: str) -> list[str]:
    """Put the provider's default first, then the rest alphabetically.

    The default is the one that has been tested end to end, so it should be the
    option under the cursor when the picker opens.
    """
    rest = [m for m in models if m != preferred]
    return ([preferred] if preferred in models else []) + rest


# -- how much of a conversation to keep --------------------------------------

UNKNOWN_BUDGET = 48_000
# More than this costs more on every step, and models get worse at finding what
# matters in it. A starting guess, not a measured number.
MAX_BUDGET = 150_000
# Room for the reply, and for our token count being an estimate.
BUDGET_SHARE = 0.7
# Charged several times more per token once a request passes 100,000.
_PRICE_STEP = re.compile(r"claude-haiku-5[.-]5")
_STEP_BUDGET = 100_000

# OpenAI is the one that does not say. Low on purpose: some take far more.
_OPENAI_WINDOWS = (
    (re.compile(r"^gpt-4o"), 128_000),
    (re.compile(r"^gpt-4\.1"), 1_000_000),
    (re.compile(r"^gpt-[5-9]"), 272_000),
)

LOOKUP_SECONDS = 4
_KEEP_FOR = 30 * 86_400


def budget_for(window: int | None, model: str) -> int:
    """How big to let a conversation get, given the most the model takes."""
    if not window:
        return UNKNOWN_BUDGET
    most = _STEP_BUDGET if _PRICE_STEP.search(model.lower()) else MAX_BUDGET
    return min(most, max(2_000, int(window * BUDGET_SHARE)))


def _ask(client: Any, model: str) -> int | None:
    """The provider's answer, without letting a slow one hold up the start."""
    answer: list[int | None] = []

    def look() -> None:
        try:
            answer.append(client.context_window(model))
        except Exception:  # noqa: BLE001 - offline, refused, or it cannot say
            pass

    thread = threading.Thread(target=look, daemon=True)
    thread.start()
    thread.join(LOOKUP_SECONDS)
    return answer[0] if answer else None


def context_budget(client: Any, provider: str, model: str, remember: bool = True) -> int:
    """The limit for this model, asking the provider once a month at most.

    `remember` is off with --base-url, where the same name may be another model.
    """
    if not hasattr(client, "context_window"):
        return UNKNOWN_BUDGET
    path = auth.CONFIG_DIR / "model-sizes.json"
    # The address too: "other" is whichever service was set up last.
    key = f"{provider} {auth.get_provider(provider).base_url or ''} {model}"
    try:
        saved = json.loads(path.read_text(encoding="utf-8")) if remember else {}
        window, at = saved.get(key) or (None, 0)
    except (OSError, ValueError, TypeError, AttributeError):
        saved, window, at = {}, None, 0
    if not isinstance(window, int) or time.time() - at > _KEEP_FOR:
        window = _ask(client, model)
        if window is None and provider == "openai" and remember:
            window = next((n for name, n in _OPENAI_WINDOWS if name.match(model)), None)
        elif window is not None and remember:
            saved[key] = [window, time.time()]
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(saved), encoding="utf-8")
            except OSError:
                pass  # asked again next time
    return budget_for(window, model)
