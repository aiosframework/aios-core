from collections.abc import Iterable
from dataclasses import dataclass

from src.security.authorization import (
    Capability,
)
from src.tools.base import (
    Tool,
    ToolRiskLevel,
)
from src.tools.policy import (
    ExplicitToolCapabilityPolicy,
    MetadataToolPolicy,
    MinimumApprovalRiskPolicy,
    RoleCapabilityToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
)
from src.tools.registry import (
    ToolRegistry,
    ToolRegistryError,
)


class ToolSecurityContractError(ValueError):
    pass


_SPECIFIC_TOOL_CAPABILITIES = frozenset(
    {
        Capability.TOOL_COMPUTE,
        Capability.TOOL_EXTERNAL_IO,
        Capability.TOOL_FILESYSTEM,
        Capability.TOOL_ENTERPRISE,
        Capability.TOOL_OTHER,
    }
)


@dataclass(frozen=True)
class ToolSecurityRegistration:
    tool: Tool
    required_capability: Capability
    decision: ToolPolicyDecision

    def __post_init__(self) -> None:
        name = getattr(
            self.tool,
            "name",
            None,
        )

        if not isinstance(name, str) or not name.strip():
            raise ToolSecurityContractError("registered tool must have a non-empty name.")

        if self.required_capability not in (_SPECIFIC_TOOL_CAPABILITIES):
            raise ToolSecurityContractError("registered tool must use a specific tool capability.")

        if not isinstance(
            self.decision,
            ToolPolicyDecision,
        ):
            raise ToolSecurityContractError(
                "registered tool decision must be a ToolPolicyDecision."
            )


@dataclass(frozen=True)
class ToolSecurityContract:
    registry: ToolRegistry
    policy: ToolPolicy


def build_tool_security_contract(
    registrations: Iterable[ToolSecurityRegistration],
    *,
    minimum_approval_risk: (ToolRiskLevel) = ToolRiskLevel.MEDIUM,
) -> ToolSecurityContract:
    registry = ToolRegistry()

    tool_decisions: dict[
        str,
        ToolPolicyDecision,
    ] = {}

    tool_capabilities: dict[
        str,
        Capability,
    ] = {}

    for registration in registrations:
        if not isinstance(
            registration,
            ToolSecurityRegistration,
        ):
            raise ToolSecurityContractError("registration must be a ToolSecurityRegistration.")

        normalized = registration.tool.name.strip().lower()

        if normalized in tool_decisions:
            raise ToolSecurityContractError("duplicate normalized tool registration.")

        try:
            registry.register(registration.tool)
        except ToolRegistryError as exc:
            raise ToolSecurityContractError(str(exc)) from exc

        tool_decisions[normalized] = registration.decision

        tool_capabilities[normalized] = registration.required_capability

    metadata_policy = MetadataToolPolicy(tool_decisions=tool_decisions)

    risk_policy = MinimumApprovalRiskPolicy(
        metadata_policy,
        minimum_approval_risk=(minimum_approval_risk),
    )

    capability_policy = ExplicitToolCapabilityPolicy(
        risk_policy,
        tool_capabilities=(tool_capabilities),
    )

    policy = RoleCapabilityToolPolicy(
        capability_policy,
        required_capability=(Capability.TOOL_EXECUTE),
    )

    return ToolSecurityContract(
        registry=registry,
        policy=policy,
    )
