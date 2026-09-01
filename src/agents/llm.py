from src.agents.base import (
    AgentError,
    AgentRequest,
    AgentResult,
)
from src.llm.gateway import (
    LiteLLMGateway,
    LLMGatewayError,
)
from src.llm.router import (
    ModelRouter,
    ModelRoutingError,
)


class LLMAgent:
    def __init__(
        self,
        name: str,
        gateway: LiteLLMGateway,
        router: ModelRouter,
        profile: str = "free",
    ):
        self._name = name
        self.gateway = gateway
        self.router = router
        self.profile = profile

    @property
    def name(self) -> str:
        return self._name

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        try:
            model = self.router.select(
                self.profile
            )
        except ModelRoutingError as exc:
            raise AgentError(
                str(exc)
            ) from exc

        try:
            result = self.gateway.chat(
                [
                    {
                        "role": "user",
                        "content": request.message,
                    }
                ],
                model=model,
            )
        except LLMGatewayError as exc:
            raise AgentError(
                str(exc)
            ) from exc

        return AgentResult(
            response=result["response"],
            metadata={
                "agent": self.name,
                "profile": self.profile,
                "model": result["model"],
            },
        )
