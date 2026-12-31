import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from agent.schemas import FinalAction, ToolCallAction, parse_action
from tools import TOOL_REGISTRY, run_tool


# ---- structured-output parser ----------------------------------------------

def test_parse_valid_tool_call():
    raw = '{"type": "tool_call", "tool": "web_search", "arguments": {"query": "test"}, "summary": "searching"}'
    action = parse_action(raw)
    assert isinstance(action, ToolCallAction)
    assert action.tool == "web_search"
    assert action.arguments["query"] == "test"


def test_parse_valid_final():
    raw = '{"type": "final", "answer": "The answer is 42.", "summary": "done"}'
    action = parse_action(raw)
    assert isinstance(action, FinalAction)
    assert "42" in action.answer


def test_parse_strips_markdown_fences():
    raw = '```json\n{"type": "final", "answer": "ok", "summary": "done"}\n```'
    action = parse_action(raw)
    assert isinstance(action, FinalAction)


def test_parse_rejects_malformed_json():
    with pytest.raises(ValueError):
        parse_action("this is not json at all")


def test_parse_rejects_missing_type():
    with pytest.raises(ValueError):
        parse_action('{"tool": "web_search"}')


def test_parse_rejects_unknown_tool():
    with pytest.raises(ValueError):
        parse_action('{"type": "tool_call", "tool": "run_shell_command", "arguments": {}, "summary": "x"}')


def test_parse_rejects_unknown_type():
    with pytest.raises(ValueError):
        parse_action('{"type": "chit_chat", "answer": "hi"}')


# ---- tool registry ----------------------------------------------------------

def test_registry_has_three_core_tools():
    assert {"web_search", "read_webpage", "calculator"}.issubset(TOOL_REGISTRY.keys())


def test_run_tool_unknown_tool_name():
    result = run_tool("delete_everything", {})
    assert result.ok is False
    assert "does not exist" in result.observation


def test_run_tool_calculator_via_registry():
    result = run_tool("calculator", {"expression": "3 * 3"})
    assert result.ok is True
    assert "9" in result.observation


def test_run_tool_read_webpage_rejects_bad_scheme():
    result = run_tool("read_webpage", {"url": "javascript:alert(1)"})
    assert result.ok is False
