"""Prompt caching: asking for it where a provider wants to be asked.

A provider keeps what it has already read and charges far less for it when the next
request starts with exactly the same text. Most do that unasked. Claude has to be
told where to save, and some services route better when told which requests belong
to one conversation. All of that is here; keeping the start of a conversation
unchanged is the loop's half of the job.

Only for requests that carry tools, which is what the agent's own turns are.
Summaries and safety checks are asked once, and saving costs extra on Claude.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

MARK = {"type": "ephemeral"}

# Model families that save only where a request is marked, wherever they are served.
_MARKED_FAMILIES = ("claude", "qwen")
# Services documented to take a conversation key in the body. Others may refuse a
# field they do not know, and mostly cache without one.
_KEYED_HOSTS = ("api.openai.com", "api.x.ai", "api.mistral.ai", "openrouter.ai")


def needs_marks(model: str) -> bool:
    name = model.lower()
    return any(family in name for family in _MARKED_FAMILIES)


def takes_key(host: str) -> bool:
    return host in _KEYED_HOSTS


def _mark_last_block(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, str):
        if not content.strip():
            return message  # an empty block cannot be marked
        return {**message, "content": [{"type": "text", "text": content, "cache_control": MARK}]}
    if isinstance(content, list) and content:
        return {**message, "content": [*content[:-1], {**content[-1], "cache_control": MARK}]}
    return message


def mark_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark the system prompt and the last two things the model was sent.

    Two, not one: a reminder is sometimes added to the newest tool result in what is
    sent only, so that copy never matches again. The one before it has gone back to
    its real text by then, and is what the next request can be read from.
    """
    out = list(messages)
    if out and out[0].get("role") == "system":
        out[0] = _mark_last_block(out[0])
    # One per turn: results answering the same turn are a single step back.
    turns = [
        i
        for i, m in enumerate(out)
        if m.get("role") in ("user", "tool")
        and (i + 1 == len(out) or out[i + 1].get("role") not in ("user", "tool"))
    ]
    for i in turns[-2:]:
        out[i] = _mark_last_block(out[i])
    return out


def cache_counts(usage: Any) -> tuple[int, int]:
    """(read from cache, saved to cache) from OpenAI-shaped usage.

    Every service that reports these includes them in `prompt_tokens`.
    """
    details = getattr(usage, "prompt_tokens_details", None)

    def first(*pairs: tuple[Any, str]) -> int:
        for source, name in pairs:
            value = source.get(name) if isinstance(source, dict) else getattr(source, name, None)
            if isinstance(value, int) and value > 0:
                return value
        return 0

    read = first((details, "cached_tokens"), (usage, "prompt_cache_hit_tokens"))  # DeepSeek's
    saved = first((details, "cache_write_tokens"), (usage, "cache_creation_input_tokens"))
    return read, saved
