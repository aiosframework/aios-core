from dataclasses import dataclass

from src.agents.base import (
    AgentAuthorizationError,
    AgentError,
    AgentRequest,
    AgentResult,
)
from src.llm.gateway import (
    LiteLLMGateway,
    LLMGatewayError,
    LLMToolDefinition,
)
from src.llm.router import (
    ModelRouter,
    ModelRoutingError,
)
from src.memory.base import MemoryMessage
from src.sessions.conversation_service import (
    ConversationOwnershipError,
    ConversationService,
    ConversationServiceError,
)


@dataclass
class LLMRunContext:
    request: AgentRequest
    model: str
    history: list[MemoryMessage]
    messages: list[dict[str, object]]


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

    def prepare(
        self,
        request: AgentRequest,
    ) -> LLMRunContext:
        try:
            model = self.router.select(self.profile)
        except ModelRoutingError as exc:
            raise AgentError(str(exc)) from exc

        history: list[MemoryMessage] = []

        if request.session_id is not None and self.conversation_service is not None:
            owner_subject = None if request.principal is None else request.principal.subject

            try:
                if owner_subject is None:
                    history = self.conversation_service.load_history(request.session_id)
                else:
                    history = self.conversation_service.load_history(
                        request.session_id,
                        owner_subject=(owner_subject),
                    )
            except ConversationOwnershipError as exc:
                raise AgentAuthorizationError(str(exc)) from exc
            except ConversationServiceError as exc:
                raise AgentError(str(exc)) from exc

        messages: list[dict[str, object]] = [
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

        return LLMRunContext(
            request=request,
            model=model,
            history=history,
            messages=messages,
        )

    def complete(
        self,
        context: LLMRunContext,
        tools: list[LLMToolDefinition] | None = None,
    ) -> dict[str, object]:
        try:
            if tools is None:
                return self.gateway.chat(
                    context.messages,
                    model=context.model,
                )

            return self.gateway.chat(
                context.messages,
                model=context.model,
                tools=tools,
            )
        except LLMGatewayError as exc:
            raise AgentError(str(exc)) from exc

    def finalize(
        self,
        context: LLMRunContext,
        response: object,
    ) -> AgentResult:
        if not isinstance(response, str) or not response.strip():
            raise AgentError(f"LLM agent '{self.name}' did not return a final response.")

        request = context.request

        if request.session_id is not None and self.conversation_service is not None:
            owner_subject = None if request.principal is None else request.principal.subject

            try:
                if owner_subject is None:
                    self.conversation_service.persist_turn(
                        session_id=(request.session_id),
                        profile=self.profile,
                        user_content=request.message,
                        assistant_content=response,
                        history=context.history,
                    )
                else:
                    self.conversation_service.persist_turn(
                        session_id=(request.session_id),
                        profile=self.profile,
                        user_content=request.message,
                        assistant_content=response,
                        history=context.history,
                        owner_subject=(owner_subject),
                    )
            except ConversationOwnershipError as exc:
                raise AgentAuthorizationError(str(exc)) from exc
            except ConversationServiceError as exc:
                raise AgentError(str(exc)) from exc

        return AgentResult(
            response=response,
            metadata={
                "agent": self.name,
                "profile": self.profile,
                "model": context.model,
            },
        )

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        context = self.prepare(request)
        result = self.complete(context)

        return self.finalize(
            context,
            result.get("response"),
        )
