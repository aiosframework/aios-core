from src.agents.base import (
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
            raise AgentNotFoundError(
                str(exc)
            ) from exc

        try:
            result = agent.run(request)
        except AgentError as exc:
            raise AgentExecutionError(
                str(exc)
            ) from exc

        if not isinstance(result, AgentResult):
            raise AgentExecutionError(
                f"agent '{name.strip().lower()}' "
                "returned an invalid result."
            )

        return result
