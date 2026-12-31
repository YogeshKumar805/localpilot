"""A safe calculator / small data-analysis tool.

Deliberately does NOT use eval(). Expressions are parsed with Python's `ast`
module and walked by hand, allowing only numeric literals, arithmetic,
comparisons, and a small whitelist of aggregate functions. Anything else
(names, attribute access, imports, comprehensions, calls to unknown
functions, ...) is rejected before it can execute.

Supports: + - * / // % ** , comparisons, parentheses, list literals, and
sum() / avg() / min() / max() / round() / abs() -- enough for percentages,
averages, and weighted scores like `0.5*8 + 0.3*7 + 0.2*9`.
"""
from __future__ import annotations

import ast
import operator

from agent.schemas import ToolResult

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_COMPARE_OPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _avg(values: list[float]) -> float:
    if not values:
        raise ValueError("avg() of an empty list")
    return sum(values) / len(values)


_FUNCTIONS = {
    "sum": sum,
    "avg": _avg,
    "mean": _avg,
    "min": min,
    "max": max,
    "round": round,
    "abs": abs,
}

_MAX_NODES = 200  # guard against pathological expressions


class UnsafeExpressionError(ValueError):
    pass


def _eval_node(node: ast.AST) -> object:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise UnsafeExpressionError(f"Unsupported constant: {node.value!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left)
        result = True
        for op, comparator in zip(node.ops, node.comparators):
            if type(op) not in _COMPARE_OPS:
                raise UnsafeExpressionError(f"Unsupported comparison: {ast.dump(op)}")
            right = _eval_node(comparator)
            result = result and _COMPARE_OPS[type(op)](left, right)
            left = right
        return result
    if isinstance(node, ast.List):
        return [_eval_node(elt) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(elt) for elt in node.elts)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise UnsafeExpressionError("Only sum/avg/min/max/round/abs functions are allowed")
        args = [_eval_node(a) for a in node.args]
        return _FUNCTIONS[node.func.id](*args)
    raise UnsafeExpressionError(f"Unsupported expression: {ast.dump(node)}")


def safe_eval(expression: str) -> float:
    """Evaluate a restricted arithmetic expression. Raises UnsafeExpressionError / ValueError / SyntaxError."""
    if len(expression) > 500:
        raise UnsafeExpressionError("Expression too long")
    tree = ast.parse(expression, mode="eval")
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_NODES:
        raise UnsafeExpressionError("Expression too complex")
    return _eval_node(tree)


def calculator(arguments: dict) -> ToolResult:
    expression = str(arguments.get("expression", "")).strip()
    if not expression:
        return ToolResult(ok=False, observation="No expression provided.", error="missing 'expression' argument")

    try:
        result = safe_eval(expression)
    except ZeroDivisionError:
        return ToolResult(ok=False, observation="Division by zero.", error="division by zero")
    except (UnsafeExpressionError, SyntaxError, ValueError, TypeError) as exc:
        return ToolResult(
            ok=False,
            observation=f"Could not evaluate '{expression}': {exc}",
            error=str(exc),
        )

    if isinstance(result, float):
        result = round(result, 4)

    observation = f"{expression} = {result}"
    return ToolResult(ok=True, observation=observation, display=observation)
