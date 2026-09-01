from uuid import uuid4

import psycopg
import redis
from qdrant_client import QdrantClient

from src.core.settings import settings
from src.llm.gateway import LLMGatewayError, llm_gateway
from src.llm.router import ModelRoutingError, model_router
from src.memory.base import MemoryMessage, MemoryStoreError
from src.memory.runtime import memory_store
from src.sessions.base import SessionRepositoryError
from src.sessions.runtime import (
    conversation_repository,
    session_repository,
)


class AIEngineError(RuntimeError):
    pass


class AIEngineInputError(ValueError):
    pass


class AIEngineDependencyError(RuntimeError):
    pass


class AIEngine:
    def _postgres_ready(self) -> bool:
        try:
            with psycopg.connect(
                host=settings.POSTGRES_HOST,
                port=settings.POSTGRES_PORT,
                dbname=settings.POSTGRES_DB,
                user=settings.POSTGRES_USER,
                password=settings.POSTGRES_PASSWORD,
                connect_timeout=2,
            ) as connection, connection.cursor() as cursor:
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
            "agents": 0,
            "memory": "ready" if memory_ready else "unavailable",
            "llm": "gateway_ready" if llm_gateway.is_ready() else "unavailable",
        }

    def _load_history(
        self,
        session_id: str,
    ) -> list[MemoryMessage]:
        try:
            history = memory_store.get_messages(
                session_id,
                limit=settings.MEMORY_MAX_MESSAGES,
            )
        except MemoryStoreError as exc:
            raise AIEngineDependencyError(str(exc)) from exc

        if history:
            return history

        try:
            persistent_messages = (
                conversation_repository.get_messages(
                    session_id,
                    limit=settings.MEMORY_MAX_MESSAGES,
                )
            )
        except SessionRepositoryError as exc:
            raise AIEngineDependencyError(str(exc)) from exc

        if not persistent_messages:
            return []

        hydrated_history = [
            MemoryMessage(
                role=message.role,
                content=message.content,
            )
            for message in persistent_messages
        ]

        try:
            for message in hydrated_history:
                memory_store.append_message(
                    session_id,
                    message,
                )
        except MemoryStoreError as exc:
            raise AIEngineDependencyError(str(exc)) from exc

        return hydrated_history

    def chat(
        self,
        message: str,
        profile: str = "free",
        session_id: str | None = None,
    ) -> dict[str, str]:
        selected_session_id = (
            str(uuid4())
            if session_id is None
            else session_id.strip()
        )

        if not selected_session_id:
            raise AIEngineInputError(
                "session_id must not be empty."
            )

        try:
            model = model_router.select(profile)
        except ModelRoutingError as exc:
            raise AIEngineInputError(str(exc)) from exc

        history = self._load_history(
            selected_session_id
        )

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
            memory_store.append_message(
                selected_session_id,
                MemoryMessage(
                    role="user",
                    content=message,
                ),
            )

            memory_store.append_message(
                selected_session_id,
                MemoryMessage(
                    role="assistant",
                    content=result["response"],
                ),
            )
        except MemoryStoreError as exc:
            raise AIEngineDependencyError(str(exc)) from exc

        try:
            conversation_repository.persist_turn(
                session_id=selected_session_id,
                profile=profile,
                user_content=message,
                assistant_content=result["response"],
            )
        except SessionRepositoryError as exc:
            raise AIEngineDependencyError(str(exc)) from exc

        return {
            "session_id": selected_session_id,
            **result,
        }


    def get_session_messages(
        self,
        session_id: str,
    ) -> list[dict[str, str]]:
        normalized_session_id = session_id.strip()

        if not normalized_session_id:
            raise AIEngineInputError(
                "session_id must not be empty."
            )

        messages = self._load_history(
            normalized_session_id
        )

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
    ) -> None:
        normalized_session_id = session_id.strip()

        if not normalized_session_id:
            raise AIEngineInputError(
                "session_id must not be empty."
            )

        try:
            memory_store.clear(normalized_session_id)
        except MemoryStoreError as exc:
            raise AIEngineDependencyError(str(exc)) from exc

        try:
            session_repository.delete(
                normalized_session_id
            )
        except SessionRepositoryError as exc:
            raise AIEngineDependencyError(str(exc)) from exc


engine = AIEngine()
