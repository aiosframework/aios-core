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


class DenyAllToolPolicy:
    def evaluate(
        self,
        tool: ToolPolicyInput,
    ) -> ToolPolicyResult:
        return ToolPolicyResult(
            decision=ToolPolicyDecision.DENY,
            reason="Tool execution is not authorized.",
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
