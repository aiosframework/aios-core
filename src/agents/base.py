from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from src.core.execution import ExecutionContext
from src.security.base import Principal


@dataclass(frozen=True)
class AgentRequest:
    message: str
    session_id: str | None = None
    principal: Principal | None = None
    approval_id: str | None = None
    context: Mapping[str, object] = field(default_factory=dict)
    execution_context: ExecutionContext = field(
        default_factory=ExecutionContext,
        repr=False,
        compare=False,
    )


@dataclass(frozen=True)
class AgentResult:
    response: str
    metadata: Mapping[str, object] = field(default_factory=dict)


class Agent(Protocol):
    @property
    def name(self) -> str: ...

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult: ...


class AgentError(RuntimeError):
    pass


class AgentAuthorizationError(AgentError):
    pass


class AgentApprovalRequiredError(AgentError):
    def __init__(
        self,
        message: str,
        *,
        approval_id: str | None = None,
    ):
        super().__init__(message)
        self.approval_id = approval_id
