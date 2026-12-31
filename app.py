"""LocalPilot -- Streamlit UI for the local multi-step research & decision agent."""
from __future__ import annotations

import json
import logging

import streamlit as st

import config
from agent.agent import Agent
from agent.schemas import AgentOutcome, AgentStep
from agent.synthesis import format_full_markdown, format_sources_markdown
from llm.ollama_client import OllamaClient
from tools import set_uploaded_files

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("localpilot.app")

st.set_page_config(page_title="LocalPilot", page_icon="🧭", layout="wide")

DEMO_PROMPTS = [
    (
        "Laptop under budget",
        "I have a budget of ₹80,000 and want a laptop for programming and running local AI models. "
        "Research suitable options, compare them, calculate a weighted score, and recommend the best one.",
    ),
    (
        "Compare AI agent frameworks",
        "Compare three popular Python approaches for building an AI agent, research their strengths and "
        "weaknesses, and recommend the best approach for a prototype that must be built in 24 hours.",
    ),
    (
        "Workstation budget split",
        "I have a ₹1,00,000 budget for a workstation. Allocate 55% to the computer, 20% to "
        "monitor/peripherals, 15% to software/cloud, and keep the rest as contingency. Calculate the "
        "budget for each category and explain the trade-offs.",
    ),
]

_TOOL_ICONS = {
    "web_search": "\U0001f50e",
    "read_webpage": "\U0001f310",
    "calculator": "\U0001f9ee",
    "read_local_file": "\U0001f4c4",
}


@st.cache_data(ttl=15, show_spinner=False)
def _check_ollama_status(base_url: str, model: str) -> tuple[bool, str]:
    client = OllamaClient(base_url=base_url, model=model)
    return client.is_available()


def _set_task_input(text: str) -> None:
    st.session_state["task_input"] = text


def _tool_icon(tool: str | None) -> str:
    return _TOOL_ICONS.get(tool or "", "\U0001f527")


def _render_plan(placeholder, plan: list[str] | None, done: bool) -> None:
    if not plan:
        placeholder.empty()
        return
    mark = "✅" if done else "•"
    body = "\n\n".join(f"{mark} {step}" for step in plan)
    placeholder.markdown(body)


def _render_activity(container, steps: list[AgentStep]) -> None:
    container.empty()
    if not steps:
        return
    with container:
        for step in steps:
            if step.action_type == "tool_call":
                icon = _tool_icon(step.tool)
                status_icon = "✅" if (step.result and step.result.ok) else "⚠️"
                title = f"Step {step.index} · {icon} {step.tool} · {status_icon} {step.summary or ''}"
                with st.expander(title, expanded=False):
                    st.caption("Arguments")
                    st.code(json.dumps(step.arguments or {}, indent=2, ensure_ascii=False), language="json")
                    if step.result is not None:
                        st.caption("Observation" if step.result.ok else "Error")
                        st.text(step.result.display or step.result.observation)
                        if not step.result.ok:
                            st.warning(step.result.error or "This tool call failed.")
            else:
                st.markdown(f"**Step {step.index} · ✅ Final synthesis** — {step.summary or ''}")


def _render_final(container, outcome: AgentOutcome) -> None:
    container.empty()
    with container:
        if outcome.error:
            st.error(f"The agent could not finish cleanly: {outcome.error}")
        if outcome.hit_max_iterations and not outcome.error:
            st.info(
                f"Reached the {config.MAX_AGENT_STEPS}-step safety limit before the model naturally "
                "concluded, so this is its best answer from the evidence gathered so far."
            )

        if outcome.final_answer:
            st.markdown("### Final Answer")
            st.markdown(outcome.final_answer)

            st.markdown("### Sources")
            st.markdown(format_sources_markdown(outcome))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Duration", f"{outcome.duration_seconds}s")
        c2.metric("Tool calls", outcome.tool_call_count)
        c3.metric("Agent steps", len(outcome.steps))
        c4.metric("Model", outcome.model)

        if outcome.final_answer:
            st.download_button(
                "Export as Markdown",
                data=format_full_markdown(outcome),
                file_name="localpilot_report.md",
                mime="text/markdown",
            )


def _run_agent_live(objective: str, uploaded: dict[str, bytes]) -> AgentOutcome | None:
    set_uploaded_files(uploaded)
    agent = Agent()

    status_placeholder = st.empty()
    st.markdown("#### Plan")
    plan_placeholder = st.empty()
    st.markdown("#### Agent Activity")
    activity_container = st.container()
    final_container = st.container()

    steps: list[AgentStep] = []
    outcome: AgentOutcome | None = None

    try:
        for event in agent.run(objective):
            if event.type == "error":
                status_placeholder.empty()
                st.error(event.data["message"])
                return None
            elif event.type == "plan":
                status_placeholder.info("Plan ready — starting tool selection...")
                _render_plan(plan_placeholder, event.data["steps"], done=False)
            elif event.type == "step":
                steps.append(event.data["step"])
                status_placeholder.info(f"Step {len(steps)} · running (max {config.MAX_AGENT_STEPS})...")
                _render_activity(activity_container, steps)
            elif event.type == "final":
                outcome = event.data["outcome"]
                _render_plan(plan_placeholder, outcome.plan, done=True)
                _render_activity(activity_container, outcome.steps)
                status_placeholder.empty()
                _render_final(final_container, outcome)
    except Exception as exc:  # noqa: BLE001 - never show a raw traceback to the evaluator
        logger.exception("Unexpected error during agent run")
        status_placeholder.empty()
        st.error(f"Something went wrong while running the agent: {exc}")
        return None

    return outcome


def main() -> None:
    st.session_state.setdefault("task_input", "")
    st.session_state.setdefault("history", [])

    st.title("LocalPilot")
    st.caption("Local Multi-Step Research & Decision Agent")
    st.write(
        "Give me a complex problem. I'll plan it, use tools, research it, and build an evidence-based answer."
    )

    ollama_ok, ollama_msg = _check_ollama_status(config.OLLAMA_BASE_URL, config.OLLAMA_MODEL)
    if not ollama_ok:
        st.error(f"**Ollama isn't ready.** {ollama_msg}")
        st.stop()

    with st.sidebar:
        st.subheader("Runtime")
        st.success(f"Ollama connected — `{config.OLLAMA_MODEL}`")
        st.caption(f"Server: {config.OLLAMA_BASE_URL}")
        st.caption(f"Max agent steps: {config.MAX_AGENT_STEPS}")
        st.caption(f"Search results per query: {config.SEARCH_RESULTS_LIMIT}")

        if st.session_state["history"]:
            st.subheader("Run history")
            for i, past in enumerate(st.session_state["history"]):
                label = past.objective[:40] + ("..." if len(past.objective) > 40 else "")
                st.caption(f"{i + 1}. {label}  ({past.duration_seconds}s, {past.tool_call_count} calls)")

    col_input, col_examples = st.columns([3, 1])
    with col_input:
        st.text_area(
            "Your task",
            key="task_input",
            height=140,
            placeholder="e.g. I have a budget of ₹80,000 and want a laptop for programming and "
            "running local AI models. Research options, compare them, and recommend the best one.",
        )
        uploaded_files = st.file_uploader(
            "Optional: attach TXT / MD / CSV files for the agent to inspect",
            type=["txt", "md", "csv"],
            accept_multiple_files=True,
        )
    with col_examples:
        st.caption("Try an example")
        for label, prompt in DEMO_PROMPTS:
            st.button(label, key=f"example_{label}", on_click=_set_task_input, args=(prompt,), use_container_width=True)

    run_col, reset_col = st.columns([1, 1])
    run_clicked = run_col.button("Run Agent", type="primary", use_container_width=True)
    reset_col.button("Reset", use_container_width=True, on_click=_set_task_input, args=("",))

    if run_clicked:
        objective = st.session_state["task_input"].strip()
        if not objective:
            st.warning("Please enter a question or task first.")
        else:
            uploaded = {f.name: f.getvalue() for f in (uploaded_files or [])}
            st.divider()
            outcome = _run_agent_live(objective, uploaded)
            if outcome is not None:
                st.session_state["history"].insert(0, outcome)
                st.session_state["history"] = st.session_state["history"][:10]


if __name__ == "__main__":
    main()
