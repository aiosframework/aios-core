from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from src.tools.base import (
    ToolCategory,
    ToolRiskLevel,
)


class ToolPolicyDecision(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    APPROVAL_REQUIRED = "approval_required"


@dataclass(frozen=True)
class ToolPolicyInput:
    name: str
    category: ToolCategory
    risk_level: ToolRiskLevel


@dataclass(frozen=True)
class ToolPolicyResult:
    decision: ToolPolicyDecision
    reason: str | None = None


class ToolPolicy(Protocol):
    def evaluate(
        self,
        tool: ToolPolicyInput,
    ) -> ToolPolicyResult: ...


def _result_for_decision(
    decision: ToolPolicyDecision,
) -> ToolPolicyResult:
    if decision is ToolPolicyDecision.ALLOW:
        reason = None
    elif (
        decision
        is ToolPolicyDecision.APPROVAL_REQUIRED
    ):
        reason = (
            "Tool execution requires approval."
        )
    else:
        reason = (
            "Tool execution is not authorized."
        )

    return ToolPolicyResult(
        decision=decision,
        reason=reason,
    )


class DenyAllToolPolicy:
    def evaluate(
        self,
        tool: ToolPolicyInput,
    ) -> ToolPolicyResult:
        return _result_for_decision(
            ToolPolicyDecision.DENY
        )


class StaticToolPolicy:
    def __init__(
        self,
        decisions: dict[
            str,
            ToolPolicyDecision,
        ],
    ):
        self._decisions = {
            name.strip().lower(): decision
            for name, decision in decisions.items()
        }

    def evaluate(
        self,
        tool: ToolPolicyInput,
    ) -> ToolPolicyResult:
        normalized = tool.name.strip().lower()

        decision = self._decisions.get(
            normalized,
            ToolPolicyDecision.DENY,
        )

        return _result_for_decision(
            decision
        )


class MetadataToolPolicy:
    def __init__(
        self,
        *,
        tool_decisions: dict[
            str,
            ToolPolicyDecision,
        ] | None = None,
        category_decisions: dict[
            ToolCategory,
            ToolPolicyDecision,
        ] | None = None,
        risk_decisions: dict[
            ToolRiskLevel,
            ToolPolicyDecision,
        ] | None = None,
    ):
        self._tool_decisions = {
            name.strip().lower(): decision
            for name, decision in (
                tool_decisions or {}
            ).items()
        }
        self._category_decisions = dict(
            category_decisions or {}
        )
        self._risk_decisions = dict(
            risk_decisions or {}
        )

    def evaluate(
        self,
        tool: ToolPolicyInput,
    ) -> ToolPolicyResult:
        normalized = tool.name.strip().lower()

        decision = self._tool_decisions.get(
            normalized
        )

        if decision is None:
            decision = (
                self._category_decisions.get(
                    tool.category
                )
            )

        if decision is None:
            decision = self._risk_decisions.get(
                tool.risk_level
            )

        if decision is None:
            decision = ToolPolicyDecision.DENY

        return _result_for_decision(
            decision
        )
