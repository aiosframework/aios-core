from typing import ClassVar

import pytest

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
    ToolPolicyDecision,
    ToolPolicyDecisionSource,
    ToolPolicyInput,
)
from src.tools.runtime import (
    tool_registry,
    tool_security_registrations,
)
from src.tools.security_contract import (
    ToolSecurityContractError,
    ToolSecurityRegistration,
    build_tool_security_contract,
)


class SyntheticTool:
    name = "synthetic"
    description = "Synthetic contract tool."
    parameters: ClassVar[dict[str, object]] = {}
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        return ToolResult(output="ok")


class MediumExternalTool:
    name = "medium-external"
    description = "Synthetic external connector."
    parameters: ClassVar[dict[str, object]] = {}
    category = ToolCategory.EXTERNAL_IO
    risk_level = ToolRiskLevel.MEDIUM

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        return ToolResult(output="external")


OPERATOR = Principal(
    subject="registration-operator",
    roles=frozenset({"operator"}),
)


def registration(
    *,
    tool=None,
    capability=Capability.TOOL_COMPUTE,
    decision=ToolPolicyDecision.ALLOW,
):
    if tool is None:
        tool = SyntheticTool()

    return ToolSecurityRegistration(
        tool=tool,
        required_capability=(capability),
        decision=decision,
    )


def test_registration_builds_registry_and_policy_together():
    contract = build_tool_security_contract(
        [
            registration(),
        ]
    )

    assert contract.registry.names() == ["synthetic"]

    result = contract.policy.evaluate(
        ToolPolicyInput(
            name="synthetic",
            category=(ToolCategory.COMPUTE),
            risk_level=(ToolRiskLevel.LOW),
            principal=OPERATOR,
        )
    )

    assert result.decision is ToolPolicyDecision.ALLOW

    assert result.source is ToolPolicyDecisionSource.TOOL


def test_registration_rejects_non_tool_capability():
    with pytest.raises(
        ToolSecurityContractError,
        match="specific tool capability",
    ):
        registration(capability=(Capability.APPROVAL_READ))


def test_registration_rejects_generic_tool_execute():
    with pytest.raises(
        ToolSecurityContractError,
        match="specific tool capability",
    ):
        registration(capability=(Capability.TOOL_EXECUTE))


def test_registration_rejects_string_decision():
    with pytest.raises(
        ToolSecurityContractError,
        match="ToolPolicyDecision",
    ):
        ToolSecurityRegistration(
            tool=SyntheticTool(),
            required_capability=(Capability.TOOL_COMPUTE),
            decision="allow",
        )


def test_duplicate_normalized_registration_is_rejected():
    first = SyntheticTool()
    second = SyntheticTool()

    second.name = " Synthetic "

    with pytest.raises(
        ToolSecurityContractError,
        match="duplicate",
    ):
        build_tool_security_contract(
            [
                registration(tool=first),
                registration(tool=second),
            ]
        )


def test_empty_contract_is_fail_closed():
    contract = build_tool_security_contract([])

    assert contract.registry.names() == []

    result = contract.policy.evaluate(
        ToolPolicyInput(
            name="missing",
            category=(ToolCategory.COMPUTE),
            risk_level=(ToolRiskLevel.LOW),
            principal=OPERATOR,
        )
    )

    assert result.decision is ToolPolicyDecision.DENY

    assert result.source is (ToolPolicyDecisionSource.CAPABILITY)


def test_registration_preserves_medium_risk_approval_floor():
    contract = build_tool_security_contract(
        [
            registration(
                tool=(MediumExternalTool()),
                capability=(Capability.TOOL_EXTERNAL_IO),
                decision=(ToolPolicyDecision.ALLOW),
            ),
        ],
        minimum_approval_risk=(ToolRiskLevel.MEDIUM),
    )

    result = contract.policy.evaluate(
        ToolPolicyInput(
            name="medium-external",
            category=(ToolCategory.EXTERNAL_IO),
            risk_level=(ToolRiskLevel.MEDIUM),
            principal=OPERATOR,
        )
    )

    assert result.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)

    assert result.source is ToolPolicyDecisionSource.RISK


def test_runtime_registry_is_derived_from_registrations():
    registered_names = sorted(
        registration.tool.name.strip().lower() for registration in tool_security_registrations
    )

    assert tool_registry.names() == registered_names

    assert registered_names == ["calculator"]


def test_runtime_calculator_registration_is_complete():
    assert len(tool_security_registrations) == 1

    item = tool_security_registrations[0]

    assert item.tool.name == "calculator"

    assert item.required_capability is Capability.TOOL_COMPUTE

    assert item.decision is ToolPolicyDecision.ALLOW
