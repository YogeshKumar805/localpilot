"""Thin wrapper around the local Ollama HTTP API.

We use the raw HTTP API (no external LLM SDK) so the only runtime dependency
is a local Ollama server -- no API keys, no network calls to third parties.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import requests

import config


class OllamaError(Exception):
    """Base class for problems talking to Ollama."""


class OllamaConnectionError(OllamaError):
    """Ollama server is unreachable (not running, wrong URL, etc.)."""


class OllamaModelError(OllamaError):
    """The requested model isn't available on the server."""


@dataclass
class ChatResponse:
    content: str
    raw: dict


class OllamaClient:
    """Minimal client for Ollama's /api/chat endpoint."""

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: int | None = None):
        self.base_url = (base_url or config.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or config.OLLAMA_MODEL
        self.timeout = timeout or config.OLLAMA_TIMEOUT

    def is_available(self) -> tuple[bool, str]:
        """Check the server is reachable and the configured model is pulled."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
        except requests.exceptions.ConnectionError:
            return False, f"Cannot reach Ollama at {self.base_url}. Is `ollama serve` running?"
        except requests.exceptions.RequestException as exc:
            return False, f"Ollama health check failed: {exc}"

        models = [m.get("name", "") for m in resp.json().get("models", [])]
        # Ollama model names may or may not include the ":tag" suffix.
        base_names = {m.split(":")[0] for m in models}
        if self.model in models or self.model.split(":")[0] in base_names:
            return True, "ok"
        return False, (
            f"Model '{self.model}' not found locally. Available: {', '.join(models) or 'none'}. "
            f"Run: ollama pull {self.model}"
        )

    def chat(
        self,
        messages: list[dict],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
        num_predict: int = 800,
    ) -> ChatResponse:
        """Send a chat completion request. Raises OllamaError subclasses on failure."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
        if json_mode:
            payload["format"] = "json"

        try:
            resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        except requests.exceptions.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}. Start it with `ollama serve`."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise OllamaError(
                f"Ollama did not respond within {self.timeout}s. The model may be too slow for this machine."
            ) from exc

        if resp.status_code == 404:
            raise OllamaModelError(
                f"Model '{self.model}' is not available. Run: ollama pull {self.model}"
            )
        try:
            resp.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            raise OllamaError(f"Ollama returned an error: {exc}") from exc

        try:
            data = resp.json()
            content = data["message"]["content"]
        except (json.JSONDecodeError, KeyError) as exc:
            raise OllamaError(f"Unexpected response shape from Ollama: {exc}") from exc

        return ChatResponse(content=content, raw=data)
