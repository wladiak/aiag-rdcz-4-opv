"""Arithmetic (CLAUDE.md §5, the starting tool set).

The reference implementation of "a tool module" - copy this file's shape when
adding a new one.

>> WHY AN AST WALKER AND NOT eval().
>> `eval("2+2")` is one line and works. It is also arbitrary code execution
>> driven by text a language model wrote, which is text an untrusted user
>> influenced. `eval("__import__('os').system('rm -rf ~')")` is valid
>> arithmetic-looking input. The classic mitigations (blocking "__", passing
>> empty globals) are known-bypassable, so the only defensible approach is an
>> ALLOWLIST: parse to a syntax tree and refuse every node type that is not
>> arithmetic. Anything unexpected is rejected by default rather than
>> considered and permitted.
>>
>> This matters more than it looks in a toy calculator, because it is the
>> pattern for every tool that takes model-authored input: validate against
>> what you accept, never against what you fear.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from mcp_server.registry import mcp_tool

# The only operations that exist, as far as this tool is concerned.
_BINARY_OPERATORS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# A few functions and constants, because "sqrt(2)" is a reasonable thing to ask
# a calculator and refusing it teaches the model to do arithmetic in its head
# instead - which is exactly what this tool exists to prevent.
_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
}

_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}

# Guards against a single expression hanging the server. 2**10**10 is three
# characters of input and effectively infinite compute.
_MAX_EXPRESSION_LENGTH = 500
_MAX_EXPONENT = 1000


class CalculatorError(ValueError):
    """The expression was not something this calculator will evaluate."""


def _evaluate(node: ast.AST) -> Any:
    """Recursively evaluate one allowlisted node."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, complex)):
            return node.value
        raise CalculatorError(f"Only numbers are allowed, got {node.value!r}")

    if isinstance(node, ast.BinOp):
        handler = _BINARY_OPERATORS.get(type(node.op))
        if handler is None:
            raise CalculatorError(f"Operator {type(node.op).__name__} is not allowed")
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)):
            if abs(right) > _MAX_EXPONENT:
                raise CalculatorError(f"Exponent too large (limit {_MAX_EXPONENT})")
        return handler(left, right)

    if isinstance(node, ast.UnaryOp):
        handler = _UNARY_OPERATORS.get(type(node.op))
        if handler is None:
            raise CalculatorError(f"Operator {type(node.op).__name__} is not allowed")
        return handler(_evaluate(node.operand))

    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalculatorError(
            f"Unknown name {node.id!r}. Known constants: "
            f"{', '.join(sorted(_CONSTANTS))}"
        )

    if isinstance(node, ast.Call):
        # ast.Name only - `math.sqrt(2)` is an Attribute node and stays refused,
        # because attribute access is the doorway to everything dangerous.
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            name = getattr(node.func, "id", "<expression>")
            raise CalculatorError(
                f"Unknown function {name!r}. Available: "
                f"{', '.join(sorted(_FUNCTIONS))}"
            )
        if node.keywords:
            raise CalculatorError("Keyword arguments are not supported")
        return _FUNCTIONS[node.func.id](*[_evaluate(arg) for arg in node.args])

    if isinstance(node, (ast.List, ast.Tuple)):
        # So that sum([1,2,3]) and max(1,2) both work.
        return [_evaluate(element) for element in node.elts]

    raise CalculatorError(
        f"{type(node).__name__} is not allowed in an arithmetic expression"
    )


@mcp_tool(
    description=(
        "Evaluate an arithmetic expression and return the exact result. Use "
        "this for ANY calculation rather than working it out yourself - "
        "language models make silent arithmetic errors. Supports + - * / // % "
        "**, parentheses, the constants pi/e/tau, and the functions abs, "
        "round, min, max, sum, sqrt, log, log10, exp, sin, cos, tan, floor, "
        "ceil, factorial. Example: 'sqrt(2) * (3 + 4) ** 2'. Returns the "
        "numeric result as a string, or an error message explaining what was "
        "rejected."
    )
)
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression."""
    expression = expression.strip()

    if not expression:
        return "Error: empty expression."
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        return f"Error: expression longer than {_MAX_EXPRESSION_LENGTH} characters."

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        return f"Error: {expression!r} is not a valid expression ({exc.msg})."

    try:
        result = _evaluate(tree)
    except CalculatorError as exc:
        return f"Error: {exc}"
    except ZeroDivisionError:
        return "Error: division by zero."
    except (OverflowError, ValueError) as exc:
        # ValueError covers e.g. sqrt(-1) and factorial(-1).
        return f"Error: {exc}"

    # Return "4" rather than "4.0" when the result is a whole number. The model
    # copies this string into its answer verbatim, and "4.0 apples" reads badly.
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)
