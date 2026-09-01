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
from src.sessions.conversation_service import (
    ConversationService,
    ConversationServiceError,
)


class LLMAgent:
    def __init__(
        self,
        name: str,
        gateway: LiteLLMGateway,
        router: ModelRouter,
        profile: str = "free",
        conversation_service: ConversationService | None = None,
    ):
        self._name = name
        self.gateway = gateway
        self.router = router
        self.profile = profile
        self.conversation_service = conversation_service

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

        history = []

        if (
            request.session_id is not None
            and self.conversation_service is not None
        ):
            try:
                history = (
                    self.conversation_service.load_history(
                        request.session_id
                    )
                )
            except ConversationServiceError as exc:
                raise AgentError(
                    str(exc)
                ) from exc

        messages = [
            {
                "role": item.role,
                "content": item.content,
            }
            for item in history
        ]

        messages.append(
            {
                "role": "user",
                "content": request.message,
            }
        )

        try:
            result = self.gateway.chat(
                messages,
                model=model,
            )
        except LLMGatewayError as exc:
            raise AgentError(
                str(exc)
            ) from exc

        if (
            request.session_id is not None
            and self.conversation_service is not None
        ):
            try:
                self.conversation_service.persist_turn(
                    session_id=request.session_id,
                    profile=self.profile,
                    user_content=request.message,
                    assistant_content=result["response"],
                    history=history,
                )
            except ConversationServiceError as exc:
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
