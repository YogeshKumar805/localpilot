"""Tool registry: the single source of truth for which tools the agent can call.

Adding a tool means writing a function of shape `(arguments: dict) -> ToolResult`
and adding one entry here -- the agent prompt, validation, and dispatch all
derive from this registry, so nothing about tool wiring is hardcoded per-task.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from agent.schemas import ToolResult
from tools.calculator import calculator
from tools.file_reader import read_local_file
from tools.web_search import web_search
from tools.webpage_reader import read_webpage


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    arg_hint: str  # shown to the LLM as an example of the arguments object
    func: Callable[[dict], ToolResult]


# Populated by the UI (via set_uploaded_files) before a run, so the file-reader
# tool can share the same uniform `(arguments: dict) -> ToolResult` signature
# as every other tool instead of needing special-cased plumbing through the
# agent loop.
_uploaded_files: dict[str, bytes] = {}


def set_uploaded_files(files: dict[str, bytes]) -> None:
    global _uploaded_files
    _uploaded_files = files


def _read_local_file_tool(arguments: dict) -> ToolResult:
    return read_local_file(arguments, _uploaded_files)


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "web_search": ToolSpec(
        name="web_search",
        description="Search the web for current information. Use for facts, prices, comparisons, or anything that may have changed since training.",
        arg_hint='{"query": "best budget laptops for programming 2026"}',
        func=web_search,
    ),
    "read_webpage": ToolSpec(
        name="read_webpage",
        description="Fetch a URL (usually one found via web_search) and extract its readable text for closer inspection.",
        arg_hint='{"url": "https://example.com/article"}',
        func=read_webpage,
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate arithmetic safely: percentages, averages, weighted scores, comparisons. Supports sum()/avg()/min()/max()/round().",
        arg_hint='{"expression": "0.5*8 + 0.3*7 + 0.2*9"}',
        func=calculator,
    ),
    "read_local_file": ToolSpec(
        name="read_local_file",
        description="Read a TXT/MD/CSV file the user attached in the UI, by filename. Only useful if the user mentioned an attached file.",
        arg_hint='{"filename": "data.csv"}',
        func=_read_local_file_tool,
    ),
}


def run_tool(name: str, arguments: dict) -> ToolResult:
    spec = TOOL_REGISTRY.get(name)
    if spec is None:
        return ToolResult(
            ok=False,
            observation=f"Tool '{name}' does not exist. Available tools: {', '.join(TOOL_REGISTRY)}",
            error="unknown tool",
        )
    try:
        return spec.func(arguments)
    except Exception as exc:  # noqa: BLE001 - a buggy tool must not crash the agent loop
        return ToolResult(ok=False, observation=f"Tool '{name}' raised an unexpected error: {exc}", error=str(exc))


def tools_prompt_block() -> str:
    """Render the tool registry as text for the agent's system prompt."""
    lines = []
    for spec in TOOL_REGISTRY.values():
        lines.append(f'- {spec.name}({spec.arg_hint}) -- {spec.description}')
    return "\n".join(lines)
