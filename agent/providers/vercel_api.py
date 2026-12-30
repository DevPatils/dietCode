"""Vercel AI Gateway: one key for models from many companies.

It serves the OpenAI protocol, so only the address and the model list differ.
"""

from __future__ import annotations

from typing import Any

from .caching import needs_marks
from .openai_api import OpenAITransport

DEFAULT_BASE_URL = "https://ai-gateway.vercel.sh/v1"


class VercelTransport(OpenAITransport):
    provider = "vercel"

    def __init__(
        self, api_key: str, base_url: str | None = None, timeout: float = 120.0
    ):
        super().__init__(api_key, base_url=base_url or DEFAULT_BASE_URL, timeout=timeout)

    def _with_caching(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        kwargs = {
            **super()._with_caching(kwargs),
            "extra_headers": {"x-session-affinity": self._session},
        }
        if not needs_marks(kwargs["model"]):
            # It knows which of the rest need marking, and leaves the others alone.
            kwargs["extra_body"] = {"providerOptions": {"gateway": {"caching": "auto"}}}
        return kwargs

    def list_models(self) -> list[str]:
        """Only what can drive the loop: the gateway lists video and speech too.

        It says what each model is, which beats guessing from the name.
        """
        return [
            str(m.id)
            for m in self._client.models.list().data
            if getattr(m, "type", None) in (None, "language")
            and "tool-use" in (getattr(m, "tags", None) or ["tool-use"])
            and not str(m.id).endswith("-batch")  # answers later, not in a turn
        ]
