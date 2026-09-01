from src.tools.policy import (
    DenyAllToolPolicy,
    StaticToolPolicy,
    ToolPolicyDecision,
)


def test_deny_all_policy_denies_tool():
    result = (
        DenyAllToolPolicy()
        .evaluate("calculator")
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
        "CALCULATOR"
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
        "filesystem"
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
        "browser"
    )

    assert (
        result.decision
        is (
            ToolPolicyDecision
            .APPROVAL_REQUIRED
        )
    )
    assert result.reason is not None
