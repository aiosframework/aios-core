from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from src.security.base import Principal
from src.tools.base import (
    ToolCategory,
    ToolRiskLevel,
)


class ToolCapability(str, Enum):
    EXECUTE = "tool.execute"


class ToolPolicyDecision(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    APPROVAL_REQUIRED = "approval_required"


class ToolPolicyDecisionSource(str, Enum):
    CAPABILITY = "capability"
    TOOL = "tool"
    CATEGORY = "category"
    RISK = "risk"
    DEFAULT = "default"


@dataclass(frozen=True)
class ToolPolicyInput:
    name: str
    category: ToolCategory
    risk_level: ToolRiskLevel
    principal: Principal | None = None


@dataclass(frozen=True)
class ToolPolicyResult:
    decision: ToolPolicyDecision
    source: ToolPolicyDecisionSource
    reason: str | None = None


class ToolPolicyConfigurationError(ValueError):
    pass


class ToolPolicy(Protocol):
    def evaluate(
        self,
        tool: ToolPolicyInput,
    ) -> ToolPolicyResult: ...


def _result_for_decision(
    decision: ToolPolicyDecision,
    source: ToolPolicyDecisionSource,
) -> ToolPolicyResult:
    if decision is ToolPolicyDecision.ALLOW:
        reason = None
    elif decision is ToolPolicyDecision.APPROVAL_REQUIRED:
        reason = "Tool execution requires approval."
    else:
        reason = "Tool execution is not authorized."

    return ToolPolicyResult(
        decision=decision,
        source=source,
        reason=reason,
    )


class DenyAllToolPolicy:
    def evaluate(
        self,
        tool: ToolPolicyInput,
    ) -> ToolPolicyResult:
        return _result_for_decision(
            ToolPolicyDecision.DENY,
            ToolPolicyDecisionSource.DEFAULT,
        )


def _validate_tool_decisions(
    decisions: dict[
        str,
        ToolPolicyDecision,
    ]
    | None,
) -> dict[str, ToolPolicyDecision]:
    normalized: dict[
        str,
        ToolPolicyDecision,
    ] = {}

    for name, decision in (decisions or {}).items():
        if not isinstance(name, str):
            raise ToolPolicyConfigurationError("Tool policy name must be a string.")

        normalized_name = name.strip().lower()

        if not normalized_name:
            raise ToolPolicyConfigurationError("Tool policy name must not be empty.")

        if not isinstance(
            decision,
            ToolPolicyDecision,
        ):
            raise ToolPolicyConfigurationError(
                f"Tool policy decision for '{normalized_name}' must be a ToolPolicyDecision."
            )

        if normalized_name in normalized:
            raise ToolPolicyConfigurationError(f"Duplicate tool policy name: {normalized_name}")

        normalized[normalized_name] = decision

    return normalized


def _validate_category_decisions(
    decisions: dict[
        ToolCategory,
        ToolPolicyDecision,
    ]
    | None,
) -> dict[
    ToolCategory,
    ToolPolicyDecision,
]:
    validated: dict[
        ToolCategory,
        ToolPolicyDecision,
    ] = {}

    for category, decision in (decisions or {}).items():
        if not isinstance(
            category,
            ToolCategory,
        ):
            raise ToolPolicyConfigurationError("Tool policy category key must be a ToolCategory.")

        if not isinstance(
            decision,
            ToolPolicyDecision,
        ):
            raise ToolPolicyConfigurationError(
                "Tool policy decision for category "
                f"'{category.value}' must be "
                "a ToolPolicyDecision."
            )

        validated[category] = decision

    return validated


def _validate_risk_decisions(
    decisions: dict[
        ToolRiskLevel,
        ToolPolicyDecision,
    ]
    | None,
) -> dict[
    ToolRiskLevel,
    ToolPolicyDecision,
]:
    validated: dict[
        ToolRiskLevel,
        ToolPolicyDecision,
    ] = {}

    for risk_level, decision in (decisions or {}).items():
        if not isinstance(
            risk_level,
            ToolRiskLevel,
        ):
            raise ToolPolicyConfigurationError("Tool policy risk key must be a ToolRiskLevel.")

        if not isinstance(
            decision,
            ToolPolicyDecision,
        ):
            raise ToolPolicyConfigurationError(
                f"Tool policy decision for risk '{risk_level.value}' must be a ToolPolicyDecision."
            )

        validated[risk_level] = decision

    return validated


class MetadataToolPolicy:
    def __init__(
        self,
        *,
        tool_decisions: dict[
            str,
            ToolPolicyDecision,
        ]
        | None = None,
        category_decisions: dict[
            ToolCategory,
            ToolPolicyDecision,
        ]
        | None = None,
        risk_decisions: dict[
            ToolRiskLevel,
            ToolPolicyDecision,
        ]
        | None = None,
    ):
        self._tool_decisions = _validate_tool_decisions(tool_decisions)
        self._category_decisions = _validate_category_decisions(category_decisions)
        self._risk_decisions = _validate_risk_decisions(risk_decisions)

    def evaluate(
        self,
        tool: ToolPolicyInput,
    ) -> ToolPolicyResult:
        normalized = tool.name.strip().lower()

        decision = self._tool_decisions.get(normalized)

        if decision is not None:
            source = ToolPolicyDecisionSource.TOOL
        else:
            decision = self._category_decisions.get(tool.category)

            if decision is not None:
                source = ToolPolicyDecisionSource.CATEGORY
            else:
                decision = self._risk_decisions.get(tool.risk_level)

                if decision is not None:
                    source = ToolPolicyDecisionSource.RISK
                else:
                    decision = ToolPolicyDecision.DENY
                    source = ToolPolicyDecisionSource.DEFAULT

        return _result_for_decision(
            decision,
            source,
        )


class RoleCapabilityToolPolicy:
    def __init__(
        self,
        policy: ToolPolicy,
        *,
        role_capabilities: dict[
            str,
            frozenset[ToolCapability],
        ],
    ):
        self._policy = policy
        self._role_capabilities = self._validate_role_capabilities(role_capabilities)

    @staticmethod
    def _validate_role_capabilities(
        role_capabilities: dict[
            str,
            frozenset[ToolCapability],
        ],
    ) -> dict[
        str,
        frozenset[ToolCapability],
    ]:
        normalized = {}

        for role, capabilities in role_capabilities.items():
            if not isinstance(role, str) or not role.strip():
                raise ToolPolicyConfigurationError("tool policy role must be a non-empty string.")

            normalized_role = role.strip().lower()

            if normalized_role in normalized:
                raise ToolPolicyConfigurationError(
                    f"Duplicate normalized tool policy role: {normalized_role}"
                )

            try:
                normalized_capabilities = frozenset(capabilities)
            except TypeError as exc:
                raise ToolPolicyConfigurationError(
                    "tool policy capabilities must be iterable."
                ) from exc

            if any(
                not isinstance(
                    capability,
                    ToolCapability,
                )
                for capability in normalized_capabilities
            ):
                raise ToolPolicyConfigurationError(
                    "tool policy capabilities must be ToolCapability values."
                )

            normalized[normalized_role] = normalized_capabilities

        return normalized

    def evaluate(
        self,
        tool: ToolPolicyInput,
    ) -> ToolPolicyResult:
        principal = tool.principal

        if principal is None:
            return _result_for_decision(
                ToolPolicyDecision.DENY,
                (ToolPolicyDecisionSource.CAPABILITY),
            )

        granted = set()

        for role in principal.roles:
            granted.update(
                self._role_capabilities.get(
                    role.strip().lower(),
                    frozenset(),
                )
            )

        if ToolCapability.EXECUTE not in granted:
            return _result_for_decision(
                ToolPolicyDecision.DENY,
                (ToolPolicyDecisionSource.CAPABILITY),
            )

        return self._policy.evaluate(tool)
