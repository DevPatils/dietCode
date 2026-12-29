"""Any other service that speaks the OpenAI protocol, at an address the user gives.

OpenRouter, xAI, DeepSeek, Mistral, Ollama and most of the rest do.
"""

from __future__ import annotations

from .base import TransportError
from .openai_api import OpenAITransport


class OtherTransport(OpenAITransport):
    provider = "other"

    def __init__(
        self, api_key: str, base_url: str | None = None, timeout: float = 120.0
    ):
        if not base_url:
            # The parent would fall back to OpenAI's address, and send it a key
            # that belongs to someone else.
            raise TransportError("no address set. Run `dietcode login other`.")
        super().__init__(api_key, base_url=base_url, timeout=timeout)

    def check_key(self) -> None:
        if self._client.base_url.host == "openrouter.ai":
            # Its model list is public, so listing would accept any key at all.
            self._client.get("/key", cast_to=object)
            return
        super().check_key()

    def list_models(self) -> list[str]:
        """Without the ones a service says cannot call tools, where it says so."""
        return [
            str(m.id)
            for m in self._client.models.list().data
            if "tools" in (getattr(m, "supported_parameters", None) or ["tools"])
        ]
