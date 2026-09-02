import pytest

from src.security.authorization import (
    Capability,
    principal_has_capability,
)
from src.security.base import Principal
from src.tools.base import (
    ToolCategory,
    ToolRequest,
    ToolRiskLevel,
)
from src.tools.policy import (
    RoleCapabilityToolPolicy,
    ToolPolicyDecision,
    ToolPolicyDecisionSource,
    ToolPolicyInput,
)
from src.tools.runtime import (
    tool_policy,
    tool_service,
)
from src.tools.service import (
    ToolAuthorizationError,
)

OPERATOR = Principal(
    subject="runtime-operator",
    roles=frozenset({"operator"}),
)

VIEWER = Principal(
    subject="runtime-viewer",
    roles=frozenset({"viewer"}),
)


def test_runtime_requires_tool_execute_capability():
    assert isinstance(
        tool_policy,
        RoleCapabilityToolPolicy,
    )

    assert principal_has_capability(
        OPERATOR,
        Capability.TOOL_EXECUTE,
    )

    assert not principal_has_capability(
        VIEWER,
        Capability.TOOL_EXECUTE,
    )

    missing = tool_policy.evaluate(
        ToolPolicyInput(
            name="calculator",
            category=ToolCategory.COMPUTE,
            risk_level=ToolRiskLevel.LOW,
        )
    )

    viewer = tool_policy.evaluate(
        ToolPolicyInput(
            name="calculator",
            category=ToolCategory.COMPUTE,
            risk_level=ToolRiskLevel.LOW,
            principal=VIEWER,
        )
    )

    for result in (
        missing,
        viewer,
    ):
        assert result.decision is ToolPolicyDecision.DENY

        assert result.source is (ToolPolicyDecisionSource.CAPABILITY)


def test_runtime_preserves_fail_closed_metadata_policy():
    calculator = tool_policy.evaluate(
        ToolPolicyInput(
            name="calculator",
            category=ToolCategory.COMPUTE,
            risk_level=ToolRiskLevel.LOW,
            principal=OPERATOR,
        )
    )

    unconfigured = tool_policy.evaluate(
        ToolPolicyInput(
            name="unconfigured-compute-tool",
            category=ToolCategory.COMPUTE,
            risk_level=ToolRiskLevel.LOW,
            principal=OPERATOR,
        )
    )

    assert calculator.decision is ToolPolicyDecision.ALLOW

    assert calculator.source is ToolPolicyDecisionSource.TOOL

    assert unconfigured.decision is ToolPolicyDecision.DENY

    assert unconfigured.source is ToolPolicyDecisionSource.CAPABILITY


def test_runtime_calculator_requires_operator_principal():
    with pytest.raises(
        ToolAuthorizationError,
        match="not authorized",
    ):
        tool_service.run(
            "calculator",
            ToolRequest(
                arguments={
                    "operation": "add",
                    "a": 20,
                    "b": 22,
                }
            ),
        )

    result = tool_service.run(
        "calculator",
        ToolRequest(
            arguments={
                "operation": "add",
                "a": 20,
                "b": 22,
            },
            principal=OPERATOR,
        ),
    )

    assert result.output == 42
