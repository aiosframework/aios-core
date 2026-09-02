from typing import ClassVar

import pytest

from src.security import authorization
from src.security.authorization import (
    Capability,
)
from src.security.base import Principal
from src.tools.base import (
    ToolCategory,
    ToolRequest,
    ToolResult,
    ToolRiskLevel,
)
from src.tools.policy import (
    ExplicitToolCapabilityPolicy,
    MetadataToolPolicy,
    MinimumApprovalRiskPolicy,
    RoleCapabilityToolPolicy,
    ToolPolicyConfigurationError,
    ToolPolicyDecision,
    ToolPolicyDecisionSource,
    ToolPolicyInput,
)
from src.tools.registry import ToolRegistry
from src.tools.runtime import tool_service
from src.tools.service import (
    ToolApprovalRequiredError,
    ToolAuthorizationError,
    ToolService,
)

OPERATOR = Principal(
    subject="tool-contract-operator",
    roles=frozenset({"operator"}),
)


def policy_input(
    *,
    name="calculator",
    risk_level=ToolRiskLevel.LOW,
    principal=OPERATOR,
):
    return ToolPolicyInput(
        name=name,
        category=ToolCategory.COMPUTE,
        risk_level=risk_level,
        principal=principal,
    )


def allow_policy():
    return MetadataToolPolicy(
        tool_decisions={
            "calculator": (ToolPolicyDecision.ALLOW),
        }
    )


def explicit_policy():
    return ExplicitToolCapabilityPolicy(
        allow_policy(),
        tool_capabilities={
            "calculator": (Capability.TOOL_COMPUTE),
        },
    )


def test_tool_without_explicit_capability_mapping_denies():
    policy = ExplicitToolCapabilityPolicy(
        allow_policy(),
        tool_capabilities={},
    )

    result = policy.evaluate(policy_input())

    assert result.decision is ToolPolicyDecision.DENY

    assert result.source is ToolPolicyDecisionSource.CAPABILITY


def test_specific_tool_capability_is_required(
    monkeypatch,
):
    monkeypatch.setitem(
        authorization.ROLE_CAPABILITIES,
        "base-tool-only",
        frozenset(
            {
                Capability.TOOL_EXECUTE,
            }
        ),
    )

    principal = Principal(
        subject="base-only",
        roles=frozenset({"base-tool-only"}),
    )

    result = explicit_policy().evaluate(policy_input(principal=principal))

    assert result.decision is ToolPolicyDecision.DENY


def test_specific_tool_capability_allows_delegation(
    monkeypatch,
):
    monkeypatch.setitem(
        authorization.ROLE_CAPABILITIES,
        "compute-tool",
        frozenset(
            {
                Capability.TOOL_EXECUTE,
                Capability.TOOL_COMPUTE,
            }
        ),
    )

    principal = Principal(
        subject="compute-operator",
        roles=frozenset({"compute-tool"}),
    )

    result = explicit_policy().evaluate(policy_input(principal=principal))

    assert result.decision is ToolPolicyDecision.ALLOW


def test_client_context_cannot_grant_specific_capability(
    monkeypatch,
):
    monkeypatch.setitem(
        authorization.ROLE_CAPABILITIES,
        "base-tool-only",
        frozenset(
            {
                Capability.TOOL_EXECUTE,
            }
        ),
    )

    principal = Principal(
        subject="base-only",
        roles=frozenset({"base-tool-only"}),
    )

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
                },
                principal=principal,
                context={
                    "capabilities": [
                        "tool.compute",
                    ],
                    "tool_execute": True,
                    "is_admin": True,
                },
            ),
        )


@pytest.mark.parametrize(
    "risk_level",
    [
        ToolRiskLevel.MEDIUM,
        ToolRiskLevel.HIGH,
    ],
)
def test_medium_and_high_allow_are_escalated_to_approval(
    risk_level,
):
    policy = MinimumApprovalRiskPolicy(
        allow_policy(),
        minimum_approval_risk=(ToolRiskLevel.MEDIUM),
    )

    result = policy.evaluate(policy_input(risk_level=risk_level))

    assert result.decision is ToolPolicyDecision.APPROVAL_REQUIRED

    assert result.source is ToolPolicyDecisionSource.RISK


def test_low_risk_explicit_allow_remains_allow():
    policy = MinimumApprovalRiskPolicy(
        allow_policy(),
        minimum_approval_risk=(ToolRiskLevel.MEDIUM),
    )

    result = policy.evaluate(policy_input(risk_level=(ToolRiskLevel.LOW)))

    assert result.decision is ToolPolicyDecision.ALLOW


def test_risk_floor_never_overrides_deny():
    policy = MinimumApprovalRiskPolicy(
        MetadataToolPolicy(
            tool_decisions={
                "calculator": (ToolPolicyDecision.DENY),
            }
        ),
        minimum_approval_risk=(ToolRiskLevel.MEDIUM),
    )

    result = policy.evaluate(policy_input(risk_level=(ToolRiskLevel.HIGH)))

    assert result.decision is ToolPolicyDecision.DENY


@pytest.mark.parametrize(
    "tool_capabilities",
    [
        {
            "calculator": "tool.compute",
        },
        {
            "   ": (Capability.TOOL_COMPUTE),
        },
    ],
)
def test_invalid_tool_capability_configuration_is_rejected(
    tool_capabilities,
):
    with pytest.raises(
        ToolPolicyConfigurationError,
    ):
        ExplicitToolCapabilityPolicy(
            allow_policy(),
            tool_capabilities=(tool_capabilities),
        )


def test_duplicate_normalized_tool_capability_is_rejected():
    with pytest.raises(
        ToolPolicyConfigurationError,
        match="duplicate",
    ):
        ExplicitToolCapabilityPolicy(
            allow_policy(),
            tool_capabilities={
                "calculator": (Capability.TOOL_COMPUTE),
                " Calculator ": (Capability.TOOL_COMPUTE),
            },
        )


class MediumExternalTool:
    name = "medium-external"
    description = "Synthetic medium-risk external tool."
    parameters: ClassVar[dict[str, object]] = {}
    category = ToolCategory.EXTERNAL_IO
    risk_level = ToolRiskLevel.MEDIUM

    def __init__(self):
        self.calls = 0

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        self.calls += 1
        return ToolResult(output="executed")


def test_medium_risk_floor_blocks_execution_until_approval():
    tool = MediumExternalTool()

    registry = ToolRegistry()
    registry.register(tool)

    policy = RoleCapabilityToolPolicy(
        ExplicitToolCapabilityPolicy(
            MinimumApprovalRiskPolicy(
                MetadataToolPolicy(
                    tool_decisions={
                        tool.name: (ToolPolicyDecision.ALLOW),
                    }
                ),
                minimum_approval_risk=(ToolRiskLevel.MEDIUM),
            ),
            tool_capabilities={
                tool.name: (Capability.TOOL_EXTERNAL_IO),
            },
        ),
        required_capability=(Capability.TOOL_EXECUTE),
    )

    service = ToolService(
        registry,
        policy=policy,
    )

    with pytest.raises(
        ToolApprovalRequiredError,
        match="requires approval",
    ):
        service.run(
            tool.name,
            ToolRequest(
                principal=OPERATOR,
            ),
        )

    assert tool.calls == 0


def test_runtime_calculator_has_explicit_compute_capability():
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
