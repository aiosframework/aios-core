from collections.abc import Mapping
from uuid import uuid4

import psycopg
import redis
from qdrant_client import QdrantClient

from src.agents.base import AgentRequest
from src.agents.runtime import agent_registry
from src.agents.service import (
    AgentApprovalRequiredServiceError,
    AgentAuthorizationServiceError,
    AgentExecutionError,
    AgentNotFoundError,
    AgentService,
)
from src.core.settings import settings
from src.llm.gateway import LLMGatewayError, llm_gateway
from src.llm.router import ModelRoutingError, model_router
from src.memory.runtime import memory_store
from src.security.base import Principal
from src.sessions.conversation_service import (
    ConversationOwnershipError,
    ConversationService,
    ConversationServiceError,
)
from src.sessions.runtime import (
    conversation_repository,
    session_repository,
)


class AIEngineError(RuntimeError):
    pass


class AIEngineApprovalRequiredError(AIEngineError):
    pass


class AIEngineAuthorizationError(AIEngineError):
    pass


class AIEngineInputError(ValueError):
    pass


class AIEngineDependencyError(RuntimeError):
    pass


def _build_agent_service() -> AgentService:
    return AgentService(registry=agent_registry)


def _build_conversation_service() -> ConversationService:
    return ConversationService(
        memory_store=memory_store,
        conversation_repository=conversation_repository,
        session_repository=session_repository,
        max_messages=settings.MEMORY_MAX_MESSAGES,
    )


class AIEngine:
    def _postgres_ready(self) -> bool:
        try:
            with (
                psycopg.connect(
                    host=settings.POSTGRES_HOST,
                    port=settings.POSTGRES_PORT,
                    dbname=settings.POSTGRES_DB,
                    user=settings.POSTGRES_USER,
                    password=settings.POSTGRES_PASSWORD,
                    connect_timeout=2,
                ) as connection,
                connection.cursor() as cursor,
            ):
                cursor.execute("SELECT 1")
                return cursor.fetchone() == (1,)
        except Exception:  # noqa: BLE001
            # Health probes report unavailable instead of propagating dependency errors.
            return False

    def _redis_ready(self) -> bool:
        try:
            client = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                socket_connect_timeout=2,
            )
            return bool(client.ping())
        except Exception:  # noqa: BLE001
            # Health probes report unavailable instead of propagating dependency errors.
            return False

    def _qdrant_ready(self) -> bool:
        try:
            client = QdrantClient(
                host=settings.QDRANT_HOST,
                port=settings.QDRANT_PORT,
                timeout=2,
            )
            client.get_collections()
            return True
        except Exception:  # noqa: BLE001
            # Health probes report unavailable instead of propagating dependency errors.
            return False

    def health(self):
        memory_ready = all(
            [
                self._postgres_ready(),
                self._redis_ready(),
                self._qdrant_ready(),
            ]
        )

        return {
            "engine": "online",
            "agents": agent_registry.count,
            "memory": "ready" if memory_ready else "unavailable",
            "llm": ("gateway_ready" if llm_gateway.is_ready() else "unavailable"),
        }

    def chat(
        self,
        message: str,
        profile: str = "free",
        session_id: str | None = None,
        principal: Principal | None = None,
    ) -> dict[str, str]:
        selected_session_id = str(uuid4()) if session_id is None else session_id.strip()

        if not selected_session_id:
            raise AIEngineInputError("session_id must not be empty.")

        try:
            model = model_router.select(profile)
        except ModelRoutingError as exc:
            raise AIEngineInputError(str(exc)) from exc

        conversation_service = _build_conversation_service()

        owner_subject = None if principal is None else principal.subject

        try:
            if owner_subject is None:
                history = conversation_service.load_history(selected_session_id)
            else:
                history = conversation_service.load_history(
                    selected_session_id,
                    owner_subject=owner_subject,
                )
        except ConversationOwnershipError as exc:
            raise AIEngineAuthorizationError(str(exc)) from exc
        except ConversationServiceError as exc:
            raise AIEngineDependencyError(str(exc)) from exc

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
                "content": message,
            }
        )

        try:
            result = llm_gateway.chat(
                messages,
                model=model,
            )
        except LLMGatewayError as exc:
            raise AIEngineError(str(exc)) from exc

        try:
            if owner_subject is None:
                conversation_service.persist_turn(
                    session_id=selected_session_id,
                    profile=profile,
                    user_content=message,
                    assistant_content=(result["response"]),
                    history=history,
                )
            else:
                conversation_service.persist_turn(
                    session_id=selected_session_id,
                    profile=profile,
                    user_content=message,
                    assistant_content=(result["response"]),
                    history=history,
                    owner_subject=owner_subject,
                )
        except ConversationOwnershipError as exc:
            raise AIEngineAuthorizationError(str(exc)) from exc
        except ConversationServiceError as exc:
            raise AIEngineDependencyError(str(exc)) from exc

        return {
            "session_id": selected_session_id,
            **result,
        }

    def run_agent(
        self,
        agent_name: str,
        message: str,
        session_id: str | None = None,
        context: Mapping[str, object] | None = None,
        principal: Principal | None = None,
    ) -> dict[str, object]:
        normalized_agent_name = agent_name.strip()

        if not normalized_agent_name:
            raise AIEngineInputError("agent_name must not be empty.")

        request = AgentRequest(
            message=message,
            session_id=session_id,
            principal=principal,
            context=({} if context is None else context),
        )

        try:
            result = _build_agent_service().run(
                normalized_agent_name,
                request,
            )
        except AgentNotFoundError as exc:
            raise AIEngineInputError(str(exc)) from exc
        except AgentApprovalRequiredServiceError as exc:
            raise AIEngineApprovalRequiredError(str(exc)) from exc
        except AgentAuthorizationServiceError as exc:
            raise AIEngineAuthorizationError(str(exc)) from exc
        except AgentExecutionError as exc:
            raise AIEngineError(str(exc)) from exc

        return {
            "response": result.response,
            "metadata": dict(result.metadata),
        }

    def get_session_messages(
        self,
        session_id: str,
        principal: Principal | None = None,
    ) -> list[dict[str, str]]:
        normalized_session_id = session_id.strip()

        if not normalized_session_id:
            raise AIEngineInputError("session_id must not be empty.")

        owner_subject = None if principal is None else principal.subject

        try:
            if owner_subject is None:
                messages = _build_conversation_service().get_messages(normalized_session_id)
            else:
                messages = _build_conversation_service().get_messages(
                    normalized_session_id,
                    owner_subject=owner_subject,
                )
        except ConversationOwnershipError as exc:
            raise AIEngineAuthorizationError(str(exc)) from exc
        except ConversationServiceError as exc:
            raise AIEngineDependencyError(str(exc)) from exc

        return [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in messages
        ]

    def clear_session(
        self,
        session_id: str,
        principal: Principal | None = None,
    ) -> None:
        normalized_session_id = session_id.strip()

        if not normalized_session_id:
            raise AIEngineInputError("session_id must not be empty.")

        owner_subject = None if principal is None else principal.subject

        try:
            if owner_subject is None:
                _build_conversation_service().clear_session(normalized_session_id)
            else:
                _build_conversation_service().clear_session(
                    normalized_session_id,
                    owner_subject=owner_subject,
                )
        except ConversationOwnershipError as exc:
            raise AIEngineAuthorizationError(str(exc)) from exc
        except ConversationServiceError as exc:
            raise AIEngineDependencyError(str(exc)) from exc


engine = AIEngine()
