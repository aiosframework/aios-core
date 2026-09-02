import pytest

from src.security.base import Principal
from src.tools.base import (
    ToolError,
    ToolRequest,
    ToolResult,
)
from src.tools.calculator import CalculatorTool
from src.tools.runtime import (
    tool_registry,
    tool_service,
)


@pytest.mark.parametrize(
    ("operation", "a", "b", "expected"),
    [
        ("add", 6, 7, 13),
        ("subtract", 10, 4, 6),
        ("multiply", 6, 7, 42),
        ("divide", 21, 3, 7),
    ],
)
def test_calculator_operations(
    operation,
    a,
    b,
    expected,
):
    tool = CalculatorTool()

    result = tool.run(
        ToolRequest(
            arguments={
                "operation": operation,
                "a": a,
                "b": b,
            }
        )
    )

    assert result == ToolResult(
        output=expected,
        metadata={
            "tool": "calculator",
            "operation": operation,
        },
    )


def test_calculator_rejects_division_by_zero():
    tool = CalculatorTool()

    with pytest.raises(
        ToolError,
        match="division by zero",
    ):
        tool.run(
            ToolRequest(
                arguments={
                    "operation": "divide",
                    "a": 42,
                    "b": 0,
                }
            )
        )


def test_calculator_rejects_unknown_operation():
    tool = CalculatorTool()

    with pytest.raises(
        ToolError,
        match="unsupported operation",
    ):
        tool.run(
            ToolRequest(
                arguments={
                    "operation": "power",
                    "a": 2,
                    "b": 8,
                }
            )
        )


def test_calculator_rejects_non_numeric_argument():
    tool = CalculatorTool()

    with pytest.raises(
        ToolError,
        match="'a' must be a number",
    ):
        tool.run(
            ToolRequest(
                arguments={
                    "operation": "add",
                    "a": "6",
                    "b": 7,
                }
            )
        )


def test_calculator_rejects_boolean_as_number():
    tool = CalculatorTool()

    with pytest.raises(
        ToolError,
        match="'a' must be a number",
    ):
        tool.run(
            ToolRequest(
                arguments={
                    "operation": "add",
                    "a": True,
                    "b": 7,
                }
            )
        )


def test_runtime_registers_calculator():
    assert tool_registry.names() == ["calculator"]


def test_calculator_runs_through_tool_service():
    result = tool_service.run(
        "calculator",
        ToolRequest(
            arguments={
                "operation": "multiply",
                "a": 6,
                "b": 7,
            },
            context={
                "source": "integration-test",
            },
            principal=Principal(
                subject="integration-operator",
                roles=frozenset({"operator"}),
            ),
        ),
    )

    assert result == ToolResult(
        output=42,
        metadata={
            "tool": "calculator",
            "operation": "multiply",
        },
    )


def test_calculator_has_trusted_metadata():
    from src.tools.base import (
        ToolCategory,
        ToolRiskLevel,
    )

    tool = CalculatorTool()

    assert tool.category is ToolCategory.COMPUTE
    assert tool.risk_level is ToolRiskLevel.LOW
