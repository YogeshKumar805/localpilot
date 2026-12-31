"""Structured-output contracts for the agent loop.

The model is asked, every iteration, to emit exactly one JSON object matching
either ToolCallAction or FinalAction. Pydantic validates the shape so a
malformed or half-hallucinated response is caught before it can crash the
loop or reach the UI.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

VALID_TOOLS = {"web_search", "read_webpage", "calculator", "read_local_file"}


class ToolCallAction(BaseModel):
    type: Literal["tool_call"]
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""


class FinalAction(BaseModel):
    type: Literal["final"]
    answer: str
    summary: str = ""


class Source(BaseModel):
    title: str
    url: str


class ToolResult(BaseModel):
    """Normalized output of any tool execution."""

    ok: bool
    observation: str  # compact text fed back to the LLM
    sources: list[Source] = Field(default_factory=list)
    display: str = ""  # richer text for the UI's expandable detail panel
    error: str | None = None


class AgentStep(BaseModel):
    """One recorded iteration of the agent loop, for the UI activity trail."""

    index: int
    action_type: Literal["tool_call", "final"]
    tool: str | None = None
    arguments: dict[str, Any] | None = None
    summary: str = ""
    result: ToolResult | None = None


class PlanResponse(BaseModel):
    steps: list[str]


class AgentOutcome(BaseModel):
    """Final result of a full agent run, consumed by the Streamlit UI."""

    objective: str
    plan: list[str]
    steps: list[AgentStep]
    final_answer: str
    sources: list[Source]
    model: str
    duration_seconds: float
    tool_call_count: int
    hit_max_iterations: bool = False
    error: str | None = None


def parse_action(raw_text: str) -> ToolCallAction | FinalAction:
    """Parse a raw LLM response string into a validated action.

    Raises ValueError with a human-readable reason on failure so the caller
    can decide whether to attempt a repair pass.
    """
    import json

    text = raw_text.strip()
    # Models sometimes wrap JSON in markdown fences despite instructions.
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Response was not valid JSON: {exc}") from exc

    if not isinstance(data, dict) or "type" not in data:
        raise ValueError("Response JSON must be an object with a 'type' field")

    action_type = data.get("type")
    try:
        if action_type == "tool_call":
            action = ToolCallAction.model_validate(data)
            if action.tool not in VALID_TOOLS:
                raise ValueError(
                    f"Unknown tool '{action.tool}'. Valid tools: {', '.join(sorted(VALID_TOOLS))}"
                )
            return action
        elif action_type == "final":
            return FinalAction.model_validate(data)
        else:
            raise ValueError(f"'type' must be 'tool_call' or 'final', got {action_type!r}")
    except ValidationError as exc:
        raise ValueError(f"Response JSON did not match expected schema: {exc}") from exc
