"""Generates the up-front task plan shown at the top of the UI.

This is a single, cheap LLM call that turns the user's objective into 3-6
short imperative steps (e.g. "Research current laptop prices"). It is
deliberately separate from the iterative tool-selection loop: the plan is a
human-readable preview of intent, not something the agent is bound to follow
mechanically step-by-step.
"""
from __future__ import annotations

import json
import logging

from agent.schemas import PlanResponse
from llm.ollama_client import ChatResponse, OllamaClient

logger = logging.getLogger("localpilot.agent.planner")

_FALLBACK_PLAN = [
    "Understand the objective",
    "Gather relevant information",
    "Analyze and compare findings",
    "Produce an evidence-based recommendation",
]

_SYSTEM_PROMPT = """You are a planning assistant. Given a user's task, break it into 3 to 6 short, \
concrete steps describing what needs to happen to answer it well (e.g. research, comparison, \
calculation, recommendation). Steps must be short imperative phrases (3-8 words), not questions.

Respond with ONLY a JSON object of this exact shape, nothing else:
{"steps": ["step one", "step two", "..."]}"""


def generate_plan(client: OllamaClient, objective: str) -> list[str]:
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": objective},
    ]
    try:
        response: ChatResponse = client.chat(messages, json_mode=True, temperature=0.2, num_predict=200)
        data = json.loads(response.content)
        plan = PlanResponse.model_validate(data)
        steps = [s.strip() for s in plan.steps if s.strip()]
        if steps:
            return steps[:6]
    except Exception as exc:  # noqa: BLE001 - planning must never crash the run
        logger.warning("Plan generation failed, using fallback plan: %s", exc)

    return list(_FALLBACK_PLAN)
