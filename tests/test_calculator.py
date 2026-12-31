import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from tools.calculator import UnsafeExpressionError, calculator, safe_eval


def test_basic_arithmetic():
    assert safe_eval("2 + 3 * 4") == 14


def test_percentage():
    assert safe_eval("80000 * 0.55") == 44000.0


def test_average_function():
    assert safe_eval("avg([8, 7, 9])") == pytest.approx(8.0)


def test_weighted_score():
    assert safe_eval("0.5*8 + 0.3*7 + 0.2*9") == pytest.approx(7.9)


def test_sum_min_max():
    assert safe_eval("sum([1, 2, 3])") == 6
    assert safe_eval("min([5, 2, 9])") == 2
    assert safe_eval("max([5, 2, 9])") == 9


def test_comparison():
    assert safe_eval("80000 > 75000") is True


def test_division_by_zero_is_handled():
    with pytest.raises(ZeroDivisionError):
        safe_eval("1 / 0")


def test_rejects_name_access():
    with pytest.raises(UnsafeExpressionError):
        safe_eval("__import__('os').system('echo hi')")


def test_rejects_attribute_access():
    with pytest.raises(Exception):
        safe_eval("(1).__class__")


def test_rejects_unknown_function():
    with pytest.raises(UnsafeExpressionError):
        safe_eval("open('secrets.txt')")


def test_calculator_tool_success():
    result = calculator({"expression": "10 + 5"})
    assert result.ok is True
    assert "15" in result.observation


def test_calculator_tool_missing_argument():
    result = calculator({})
    assert result.ok is False
    assert result.error is not None


def test_calculator_tool_invalid_expression():
    result = calculator({"expression": "2 + "})
    assert result.ok is False


def test_calculator_tool_division_by_zero():
    result = calculator({"expression": "5 / 0"})
    assert result.ok is False
    assert "zero" in result.observation.lower()
