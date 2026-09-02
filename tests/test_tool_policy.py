from src.tools.base import (
    ToolCategory,
    ToolRiskLevel,
)
from src.tools.policy import (
    DenyAllToolPolicy,
    MetadataToolPolicy,
    StaticToolPolicy,
    ToolPolicyDecision,
    ToolPolicyInput,
)


def policy_input(
    name: str,
    *,
    category: ToolCategory = (
        ToolCategory.COMPUTE
    ),
    risk_level: ToolRiskLevel = (
        ToolRiskLevel.LOW
    ),
) -> ToolPolicyInput:
    return ToolPolicyInput(
        name=name,
        category=category,
        risk_level=risk_level,
    )


def test_deny_all_policy_denies_tool():
    result = (
        DenyAllToolPolicy()
        .evaluate(
            policy_input("calculator")
        )
    )

    assert (
        result.decision
        is ToolPolicyDecision.DENY
    )
    assert result.reason is not None


def test_static_policy_allows_configured_tool():
    policy = StaticToolPolicy(
        {
            "calculator": (
                ToolPolicyDecision.ALLOW
            )
        }
    )

    result = policy.evaluate(
        policy_input("CALCULATOR")
    )

    assert (
        result.decision
        is ToolPolicyDecision.ALLOW
    )
    assert result.reason is None


def test_static_policy_denies_unconfigured_tool():
    policy = StaticToolPolicy(
        {
            "calculator": (
                ToolPolicyDecision.ALLOW
            )
        }
    )

    result = policy.evaluate(
        policy_input("filesystem")
    )

    assert (
        result.decision
        is ToolPolicyDecision.DENY
    )


def test_static_policy_can_require_approval():
    policy = StaticToolPolicy(
        {
            "browser": (
                ToolPolicyDecision.APPROVAL_REQUIRED
            )
        }
    )

    result = policy.evaluate(
        policy_input("browser")
    )

    assert (
        result.decision
        is (
            ToolPolicyDecision
            .APPROVAL_REQUIRED
        )
    )
    assert result.reason is not None


def test_metadata_policy_prefers_tool_decision():
    policy = MetadataToolPolicy(
        tool_decisions={
            " Calculator ": (
                ToolPolicyDecision.ALLOW
            ),
        },
        category_decisions={
            ToolCategory.COMPUTE: (
                ToolPolicyDecision.DENY
            ),
        },
        risk_decisions={
            ToolRiskLevel.LOW: (
                ToolPolicyDecision.DENY
            ),
        },
    )

    result = policy.evaluate(
        policy_input("CALCULATOR")
    )

    assert (
        result.decision
        is ToolPolicyDecision.ALLOW
    )
    assert result.reason is None


def test_metadata_policy_prefers_category_over_risk():
    policy = MetadataToolPolicy(
        category_decisions={
            ToolCategory.EXTERNAL_IO: (
                ToolPolicyDecision
                .APPROVAL_REQUIRED
            ),
        },
        risk_decisions={
            ToolRiskLevel.HIGH: (
                ToolPolicyDecision.ALLOW
            ),
        },
    )

    result = policy.evaluate(
        policy_input(
            "browser",
            category=(
                ToolCategory.EXTERNAL_IO
            ),
            risk_level=ToolRiskLevel.HIGH,
        )
    )

    assert (
        result.decision
        is (
            ToolPolicyDecision
            .APPROVAL_REQUIRED
        )
    )
    assert result.reason is not None


def test_metadata_policy_uses_risk_fallback():
    policy = MetadataToolPolicy(
        risk_decisions={
            ToolRiskLevel.HIGH: (
                ToolPolicyDecision.ALLOW
            ),
        },
    )

    result = policy.evaluate(
        policy_input(
            "unconfigured-tool",
            category=ToolCategory.OTHER,
            risk_level=ToolRiskLevel.HIGH,
        )
    )

    assert (
        result.decision
        is ToolPolicyDecision.ALLOW
    )
    assert result.reason is None


def test_metadata_policy_denies_without_match():
    policy = MetadataToolPolicy()

    result = policy.evaluate(
        policy_input(
            "unconfigured-tool",
            category=ToolCategory.OTHER,
            risk_level=ToolRiskLevel.MEDIUM,
        )
    )

    assert (
        result.decision
        is ToolPolicyDecision.DENY
    )
    assert result.reason is not None
