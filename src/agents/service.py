from src.agents.base import (
    AgentApprovalRequiredError,
    AgentAuthorizationError,
    AgentError,
    AgentRequest,
    AgentResult,
)
from src.agents.registry import (
    AgentRegistry,
    AgentRegistryError,
)


class AgentServiceError(RuntimeError):
    pass


class AgentNotFoundError(AgentServiceError):
    pass


class AgentExecutionError(AgentServiceError):
    pass


class AgentApprovalRequiredServiceError(AgentServiceError):
    def __init__(
        self,
        message: str,
        *,
        approval_id: str | None = None,
    ):
        super().__init__(message)
        self.approval_id = approval_id


class AgentAuthorizationServiceError(AgentServiceError):
    pass


class AgentService:
    def __init__(
        self,
        registry: AgentRegistry,
    ):
        self.registry = registry

    def run(
        self,
        name: str,
        request: AgentRequest,
    ) -> AgentResult:
        try:
            agent = self.registry.get(name)
        except AgentRegistryError as exc:
            raise AgentNotFoundError(str(exc)) from exc

        try:
            result = agent.run(request)
        except AgentApprovalRequiredError as exc:
            raise AgentApprovalRequiredServiceError(
                str(exc),
                approval_id=exc.approval_id,
            ) from exc
        except AgentAuthorizationError as exc:
            raise AgentAuthorizationServiceError(str(exc)) from exc
        except AgentError as exc:
            raise AgentExecutionError(str(exc)) from exc

        if not isinstance(result, AgentResult):
            raise AgentExecutionError(f"agent '{name.strip().lower()}' returned an invalid result.")

        return result
