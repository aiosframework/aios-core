from src.tools.base import (
    ToolCategory,
    ToolRequest,
    ToolRiskLevel,
)
from src.tools.policy import (
    MetadataToolPolicy,
    ToolPolicyDecision,
    ToolPolicyInput,
)
from src.tools.runtime import (
    tool_policy,
    tool_service,
)


def test_runtime_uses_fail_closed_metadata_policy():
    assert isinstance(
        tool_policy,
        MetadataToolPolicy,
    )

    calculator = tool_policy.evaluate(
        ToolPolicyInput(
            name="calculator",
            category=ToolCategory.COMPUTE,
            risk_level=ToolRiskLevel.LOW,
        )
    )

    unconfigured = tool_policy.evaluate(
        ToolPolicyInput(
            name="unconfigured-compute-tool",
            category=ToolCategory.COMPUTE,
            risk_level=ToolRiskLevel.LOW,
        )
    )

    assert (
        calculator.decision
        is ToolPolicyDecision.ALLOW
    )

    assert (
        unconfigured.decision
        is ToolPolicyDecision.DENY
    )


def test_runtime_calculator_still_executes():
    result = tool_service.run(
        "calculator",
        ToolRequest(
            arguments={
                "operation": "add",
                "a": 20,
                "b": 22,
            }
        ),
    )

    assert result.output == 42
