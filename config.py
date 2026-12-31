"""Central configuration, loaded from environment variables / .env with sensible defaults.

Nothing here requires a paid API key -- LocalPilot only ever talks to a local
Ollama server.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()  # no-op if .env doesn't exist; local env vars still apply


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

MAX_AGENT_STEPS: int = _int_env("MAX_AGENT_STEPS", 10)
SEARCH_RESULTS_LIMIT: int = _int_env("SEARCH_RESULTS_LIMIT", 5)
REQUEST_TIMEOUT: int = _int_env("REQUEST_TIMEOUT", 10)  # web search / page fetch timeout, seconds
MAX_PAGE_CHARS: int = _int_env("MAX_PAGE_CHARS", 3000)

# Local LLM inference on CPU can be slow, especially as conversation context grows
# across agent steps -- this is deliberately much more generous than REQUEST_TIMEOUT.
OLLAMA_TIMEOUT: int = _int_env("OLLAMA_TIMEOUT", 120)

# Hard safety ceiling so a misconfigured .env can't create an unbounded loop.
MAX_AGENT_STEPS = min(MAX_AGENT_STEPS, 15)
