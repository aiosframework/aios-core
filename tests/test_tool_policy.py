from src.tools.base import (
    ToolCategory,
    ToolRiskLevel,
)
from src.tools.policy import (
    DenyAllToolPolicy,
    StaticToolPolicy,
    ToolPolicyDecision,
    ToolPolicyInput,
)


def policy_input(
    name: str,
) -> ToolPolicyInput:
    return ToolPolicyInput(
        name=name,
        category=ToolCategory.COMPUTE,
        risk_level=ToolRiskLevel.LOW,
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
