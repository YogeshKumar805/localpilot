"""Deterministic post-processing that turns an AgentOutcome into demo-ready markdown.

Kept separate from the LLM loop on purpose: the "Sources" section is built
entirely from URLs the tools actually returned, never from model text, so the
UI can never display a citation the agent didn't really fetch.
"""
from __future__ import annotations

from agent.schemas import AgentOutcome


def format_sources_markdown(outcome: AgentOutcome) -> str:
    if not outcome.sources:
        return "_No external sources were used for this answer._"
    lines = [f"{i}. [{s.title}]({s.url})" for i, s in enumerate(outcome.sources, 1)]
    return "\n".join(lines)


def format_full_markdown(outcome: AgentOutcome) -> str:
    """Full exportable markdown report combining answer + trail + sources."""
    parts = [f"# LocalPilot Report\n", f"**Task:** {outcome.objective}\n"]

    parts.append("## Plan\n")
    parts.extend(f"- {step}" for step in outcome.plan)

    parts.append("\n## Agent Activity\n")
    for step in outcome.steps:
        if step.action_type == "tool_call":
            parts.append(f"**Step {step.index}. {step.tool}** -- {step.summary}")
            if step.result:
                status = "ok" if step.result.ok else f"error: {step.result.error}"
                parts.append(f"  - result: {status}")
        else:
            parts.append(f"**Step {step.index}. Final synthesis** -- {step.summary}")

    parts.append("\n## Final Answer\n")
    parts.append(outcome.final_answer)

    parts.append("\n## Sources\n")
    parts.append(format_sources_markdown(outcome))

    parts.append(
        f"\n---\n_Model: {outcome.model} | Duration: {outcome.duration_seconds}s | "
        f"Tool calls: {outcome.tool_call_count}_"
    )
    return "\n".join(parts)
