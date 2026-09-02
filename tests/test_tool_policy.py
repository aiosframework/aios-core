import pytest

from src.security.base import Principal
from src.tools.base import (
    ToolCategory,
    ToolRiskLevel,
)
from src.tools.policy import (
    DenyAllToolPolicy,
    MetadataToolPolicy,
    RoleCapabilityToolPolicy,
    ToolCapability,
    ToolPolicyConfigurationError,
    ToolPolicyDecision,
    ToolPolicyDecisionSource,
    ToolPolicyInput,
)


def policy_input(
    name: str,
    *,
    category: ToolCategory = (ToolCategory.COMPUTE),
    risk_level: ToolRiskLevel = (ToolRiskLevel.LOW),
) -> ToolPolicyInput:
    return ToolPolicyInput(
        name=name,
        category=category,
        risk_level=risk_level,
    )


def test_deny_all_policy_denies_tool():
    result = DenyAllToolPolicy().evaluate(policy_input("calculator"))

    assert result.decision is ToolPolicyDecision.DENY
    assert result.reason is not None


def test_metadata_policy_allows_configured_tool_name():
    policy = MetadataToolPolicy(tool_decisions={"calculator": (ToolPolicyDecision.ALLOW)})

    result = policy.evaluate(policy_input("CALCULATOR"))

    assert result.decision is ToolPolicyDecision.ALLOW
    assert result.reason is None


def test_metadata_policy_denies_unconfigured_tool_name():
    policy = MetadataToolPolicy(tool_decisions={"calculator": (ToolPolicyDecision.ALLOW)})

    result = policy.evaluate(policy_input("filesystem"))

    assert result.decision is ToolPolicyDecision.DENY


def test_metadata_policy_can_require_approval_for_tool_name():
    policy = MetadataToolPolicy(tool_decisions={"browser": (ToolPolicyDecision.APPROVAL_REQUIRED)})

    result = policy.evaluate(policy_input("browser"))

    assert result.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)
    assert result.reason is not None


def test_metadata_policy_prefers_tool_decision():
    policy = MetadataToolPolicy(
        tool_decisions={
            " Calculator ": (ToolPolicyDecision.ALLOW),
        },
        category_decisions={
            ToolCategory.COMPUTE: (ToolPolicyDecision.DENY),
        },
        risk_decisions={
            ToolRiskLevel.LOW: (ToolPolicyDecision.DENY),
        },
    )

    result = policy.evaluate(policy_input("CALCULATOR"))

    assert result.decision is ToolPolicyDecision.ALLOW
    assert result.reason is None


def test_metadata_policy_prefers_category_over_risk():
    policy = MetadataToolPolicy(
        category_decisions={
            ToolCategory.EXTERNAL_IO: (ToolPolicyDecision.APPROVAL_REQUIRED),
        },
        risk_decisions={
            ToolRiskLevel.HIGH: (ToolPolicyDecision.ALLOW),
        },
    )

    result = policy.evaluate(
        policy_input(
            "browser",
            category=(ToolCategory.EXTERNAL_IO),
            risk_level=ToolRiskLevel.HIGH,
        )
    )

    assert result.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)
    assert result.reason is not None


def test_metadata_policy_uses_risk_fallback():
    policy = MetadataToolPolicy(
        risk_decisions={
            ToolRiskLevel.HIGH: (ToolPolicyDecision.ALLOW),
        },
    )

    result = policy.evaluate(
        policy_input(
            "unconfigured-tool",
            category=ToolCategory.OTHER,
            risk_level=ToolRiskLevel.HIGH,
        )
    )

    assert result.decision is ToolPolicyDecision.ALLOW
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

    assert result.decision is ToolPolicyDecision.DENY
    assert result.reason is not None


def test_metadata_policy_rejects_empty_tool_name():
    with pytest.raises(
        ToolPolicyConfigurationError,
        match="name must not be empty",
    ):
        MetadataToolPolicy(
            tool_decisions={
                "   ": ToolPolicyDecision.ALLOW,
            }
        )


def test_metadata_policy_rejects_non_string_tool_name():
    with pytest.raises(
        ToolPolicyConfigurationError,
        match="name must be a string",
    ):
        MetadataToolPolicy(
            tool_decisions={
                42: ToolPolicyDecision.ALLOW,
            }
        )


def test_metadata_policy_rejects_duplicate_normalized_names():
    with pytest.raises(
        ToolPolicyConfigurationError,
        match="Duplicate tool policy name",
    ):
        MetadataToolPolicy(
            tool_decisions={
                "calculator": (ToolPolicyDecision.ALLOW),
                " Calculator ": (ToolPolicyDecision.DENY),
            }
        )


def test_metadata_policy_rejects_string_tool_decision():
    with pytest.raises(
        ToolPolicyConfigurationError,
        match="must be a ToolPolicyDecision",
    ):
        MetadataToolPolicy(
            tool_decisions={
                "calculator": "allow",
            }
        )


def test_metadata_policy_rejects_string_category_key():
    with pytest.raises(
        ToolPolicyConfigurationError,
        match="category key must be a ToolCategory",
    ):
        MetadataToolPolicy(
            category_decisions={
                "compute": ToolPolicyDecision.ALLOW,
            }
        )


def test_metadata_policy_rejects_string_category_decision():
    with pytest.raises(
        ToolPolicyConfigurationError,
        match="must be a ToolPolicyDecision",
    ):
        MetadataToolPolicy(
            category_decisions={
                ToolCategory.COMPUTE: "allow",
            }
        )


def test_metadata_policy_rejects_string_risk_key():
    with pytest.raises(
        ToolPolicyConfigurationError,
        match="risk key must be a ToolRiskLevel",
    ):
        MetadataToolPolicy(
            risk_decisions={
                "high": ToolPolicyDecision.DENY,
            }
        )


def test_metadata_policy_rejects_string_risk_decision():
    with pytest.raises(
        ToolPolicyConfigurationError,
        match="must be a ToolPolicyDecision",
    ):
        MetadataToolPolicy(
            risk_decisions={
                ToolRiskLevel.HIGH: "deny",
            }
        )


def test_policy_reports_tool_decision_source():
    policy = MetadataToolPolicy(
        tool_decisions={
            "calculator": ToolPolicyDecision.ALLOW,
        }
    )

    result = policy.evaluate(policy_input("calculator"))

    assert result.source is ToolPolicyDecisionSource.TOOL


def test_policy_reports_category_decision_source():
    policy = MetadataToolPolicy(
        category_decisions={ToolCategory.COMPUTE: (ToolPolicyDecision.ALLOW)}
    )

    result = policy.evaluate(policy_input("calculator"))

    assert result.source is ToolPolicyDecisionSource.CATEGORY


def test_policy_reports_risk_decision_source():
    policy = MetadataToolPolicy(risk_decisions={ToolRiskLevel.LOW: (ToolPolicyDecision.ALLOW)})

    result = policy.evaluate(policy_input("calculator"))

    assert result.source is ToolPolicyDecisionSource.RISK


def test_policy_reports_default_decision_source():
    result = MetadataToolPolicy().evaluate(policy_input("calculator"))

    assert result.decision is ToolPolicyDecision.DENY
    assert result.source is ToolPolicyDecisionSource.DEFAULT


def test_deny_all_reports_default_decision_source():
    result = DenyAllToolPolicy().evaluate(policy_input("calculator"))

    assert result.source is ToolPolicyDecisionSource.DEFAULT


def test_role_capability_policy_requires_principal():
    policy = RoleCapabilityToolPolicy(
        MetadataToolPolicy(tool_decisions={"calculator": (ToolPolicyDecision.ALLOW)}),
        role_capabilities={
            "operator": frozenset(
                {
                    ToolCapability.EXECUTE,
                }
            ),
        },
    )

    result = policy.evaluate(
        ToolPolicyInput(
            name="calculator",
            category=ToolCategory.COMPUTE,
            risk_level=ToolRiskLevel.LOW,
        )
    )

    assert result.decision is ToolPolicyDecision.DENY

    assert result.source is ToolPolicyDecisionSource.CAPABILITY


def test_role_capability_policy_denies_unprivileged_role():
    policy = RoleCapabilityToolPolicy(
        MetadataToolPolicy(tool_decisions={"calculator": (ToolPolicyDecision.ALLOW)}),
        role_capabilities={
            "operator": frozenset(
                {
                    ToolCapability.EXECUTE,
                }
            ),
        },
    )

    result = policy.evaluate(
        ToolPolicyInput(
            name="calculator",
            category=ToolCategory.COMPUTE,
            risk_level=ToolRiskLevel.LOW,
            principal=Principal(
                subject="viewer-user",
                roles=frozenset({"viewer"}),
            ),
        )
    )

    assert result.decision is ToolPolicyDecision.DENY

    assert result.source is ToolPolicyDecisionSource.CAPABILITY


def test_role_capability_policy_delegates_for_operator():
    policy = RoleCapabilityToolPolicy(
        MetadataToolPolicy(tool_decisions={"calculator": (ToolPolicyDecision.ALLOW)}),
        role_capabilities={
            "operator": frozenset(
                {
                    ToolCapability.EXECUTE,
                }
            ),
        },
    )

    result = policy.evaluate(
        ToolPolicyInput(
            name="calculator",
            category=ToolCategory.COMPUTE,
            risk_level=ToolRiskLevel.LOW,
            principal=Principal(
                subject="operator-user",
                roles=frozenset({"operator"}),
            ),
        )
    )

    assert result.decision is ToolPolicyDecision.ALLOW

    assert result.source is ToolPolicyDecisionSource.TOOL


def test_role_capability_does_not_override_metadata_deny():
    policy = RoleCapabilityToolPolicy(
        MetadataToolPolicy(tool_decisions={"calculator": (ToolPolicyDecision.ALLOW)}),
        role_capabilities={
            "operator": frozenset(
                {
                    ToolCapability.EXECUTE,
                }
            ),
        },
    )

    result = policy.evaluate(
        ToolPolicyInput(
            name="filesystem",
            category=ToolCategory.FILESYSTEM,
            risk_level=ToolRiskLevel.LOW,
            principal=Principal(
                subject="operator-user",
                roles=frozenset({"operator"}),
            ),
        )
    )

    assert result.decision is ToolPolicyDecision.DENY

    assert result.source is ToolPolicyDecisionSource.DEFAULT
