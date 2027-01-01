"""OpenAI, on the `openai` SDK.

Also the transport used for any custom `--base-url`: Ollama, vLLM and
OpenRouter all serve this protocol, and pointing the official client at them is
the whole integration.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from typing import Any

from . import _openai_shape as shape
from .base import Completion, TransportError, window_from_list
from .caching import mark_messages, needs_marks, takes_key

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAITransport:
    provider = "openai"

    def __init__(
        self, api_key: str, base_url: str | None = None, timeout: float = 120.0
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise TransportError(f"the openai SDK is not installed: {exc}") from None

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url or DEFAULT_BASE_URL,
            # The SDK defaults to 600s, so one hung request can stall a
            # benchmark task for ten minutes and then fail anyway.
            timeout=timeout,
            # The loop owns retries and their backoff; the SDK's own would
            # multiply both silently.
            max_retries=0,
        )
        self._include_usage = True
        # Random, so it says nothing about the user; the same for the whole session,
        # so its requests reach the machine that already holds the conversation.
        self._session = uuid.uuid4().hex
        self._ask_for_caching = True
        self._answers_whole: set[str] = set()  # models that cannot stream with tools

    def _with_caching(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """The same request, asking for caching in the way this service takes it."""
        if needs_marks(kwargs["model"]):
            kwargs = {**kwargs, "messages": mark_messages(kwargs["messages"])}
        if takes_key(self._client.base_url.host):
            kwargs = {**kwargs, "extra_body": {"prompt_cache_key": self._session}}
        return kwargs

    def _create(self, kwargs: dict[str, Any]) -> Any:
        """Send it, without the caching fields if the service will not have them."""
        send = self._client.chat.completions.create
        asking = self._with_caching(kwargs) if self._ask_for_caching and "tools" in kwargs else kwargs
        if asking == kwargs:
            return send(**kwargs)
        try:
            return send(**asking)
        except Exception as exc:  # noqa: BLE001 - classified by the caller
            if getattr(exc, "status_code", None) not in (400, 422) or (
                shape.failed_generation_text(exc)
                or "stream_options" in str(exc).lower()
                or _no_streaming_with_tools(exc)
            ):
                raise
            # Paying full price beats losing the turn. If that was not the reason,
            # this fails the same way and the caller sees why.
            raw = send(**kwargs)
            self._ask_for_caching = False
            return raw

    def complete(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        stream: bool = False,
        on_text: Callable[[str], None] | None = None,
    ) -> Completion:
        if stream and tools and model in self._answers_whole:
            return self._all_at_once(model, messages, tools, on_text)
        kwargs = shape.build_kwargs(
            model, shape.clean_messages(messages), tools, stream, self._include_usage
        )
        try:
            raw = self._create(kwargs)
        except Exception as exc:  # noqa: BLE001 - classified by the caller
            if stream and tools and _no_streaming_with_tools(exc):
                done = self._all_at_once(model, messages, tools, on_text)
                self._answers_whole.add(model)
                return done
            # Not every OpenAI-compatible server knows stream_options. Losing
            # the token count beats losing the turn.
            if self._include_usage and "stream_options" in str(exc).lower():
                self._include_usage = False
                kwargs = shape.build_kwargs(
                    model, shape.clean_messages(messages), tools, stream, False
                )
                raw = self._create(kwargs)
            else:
                rejected = shape.failed_generation_text(exc)
                if rejected:
                    return Completion(content=rejected, rejected=True)
                raise
        return shape.from_stream(raw, on_text) if stream else shape.from_response(raw)

    def _all_at_once(
        self,
        model: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        on_text: Callable[[str], None] | None,
    ) -> Completion:
        """The turn without streaming, for a caller that asked for it streamed."""
        done = self.complete(model=model, messages=messages, tools=tools)
        if on_text is not None and done.content and not done.rejected:
            on_text(done.content)  # it shows only what arrives this way
        return done

    def check_key(self) -> None:
        """Raise if the key is refused. Free: listing models costs no tokens."""
        self._client.models.list()

    def list_models(self) -> list[str]:
        return [str(m.id) for m in self._client.models.list().data]

    def context_window(self, model: str) -> int | None:
        return window_from_list(self._client, model)

    def is_transient(self, exc: Exception) -> bool:
        return _openai_transient(exc)

    def is_quota_exhausted(self, exc: Exception) -> bool:
        return _daily_cap(exc)


def _no_streaming_with_tools(exc: Exception) -> bool:
    """DeepSeek R1 through Vercel: "This model doesn't support tool use in streaming
    mode." There is no code for it, only the words."""
    text = str(exc).lower()
    return (
        getattr(exc, "status_code", None) in (400, 422)
        and "tool" in text
        and "streaming" in text
        and "support" in text
    )


def _openai_transient(exc: Exception) -> bool:
    """Classify by type and status, never by grepping the message.

    String-matching an error body is how the `tool_use_failed` bug hid, and a
    typed 4xx must never be retried.
    """
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status == 429 or 500 <= status < 600
    try:
        import openai
    except ImportError:  # pragma: no cover
        return False
    return isinstance(
        exc, openai.APIConnectionError | openai.APITimeoutError | openai.InternalServerError
    )


def _daily_cap(exc: Exception) -> bool:
    """A cap that will not clear during this run.

    Both a burst limit and a daily one arrive as 429, but they need opposite
    handling: backing off for hours is just a slow failure.
    """
    text = str(exc).lower()
    if "per day" in text or "tpd" in text or "rpd" in text:
        return True
    return "exceeded your current quota" in text and "perday" in text.replace("-", "")
