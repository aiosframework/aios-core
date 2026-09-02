import pytest

import src.core.engine as engine_module
from src.core.engine import (
    AIEngine,
    AIEngineDependencyError,
)
from src.memory.base import MemoryMessage, MemoryStoreError
from src.security.base import Principal
from src.sessions.base import SessionRepositoryError

TEST_PRINCIPAL = Principal(
    subject="test-operator",
    roles=frozenset({"operator"}),
)


class FakeMemoryStore:
    def __init__(self):
        self.messages = {}

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
    ):
        session_id = self._canonical_session_id(session_id)
        return self.messages.get(session_id, [])[-limit:]

    def append_message(
        self,
        session_id: str,
        message: MemoryMessage,
    ):
        session_id = self._canonical_session_id(session_id)
        self.messages.setdefault(
            session_id,
            [],
        ).append(message)

    def replace_messages(
        self,
        session_id: str,
        messages: list[MemoryMessage],
    ):
        session_id = self._canonical_session_id(session_id)
        self.messages[session_id] = list(messages)

    def clear(self, session_id: str):
        session_id = self._canonical_session_id(session_id)
        self.messages.pop(session_id, None)

    @staticmethod
    def _canonical_session_id(
        session_id,
    ):
        if not isinstance(session_id, str):
            return session_id

        prefix, separator, remainder = session_id.partition(":")

        if (
            separator
            and len(prefix) == 64
            and all(char in "0123456789abcdef" for char in prefix.lower())
        ):
            return remainder

        return session_id


class FakeRouter:
    def select(self, profile: str):
        return f"model-{profile}"


class FakeGateway:
    def chat(self, messages, model=None):
        return {
            "model": model,
            "response": "assistant response",
        }


class FakeConversationRepository:
    def __init__(
        self,
        fail=False,
        fail_reads=False,
    ):
        self.fail = fail
        self.fail_reads = fail_reads
        self.persisted = []
        self.history = []

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
        owner_subject=None,
    ):
        if self.fail_reads:
            raise SessionRepositoryError("PostgreSQL conversation repository operation failed.")

        return self.history[-limit:]

    def persist_turn(
        self,
        session_id: str,
        profile: str,
        user_content: str,
        assistant_content: str,
        owner_subject=None,
    ):
        if self.fail:
            raise SessionRepositoryError("PostgreSQL conversation repository operation failed.")

        self.persisted.append(
            (
                session_id,
                profile,
                user_content,
                assistant_content,
            )
        )


class FakeSessionRepository:
    def __init__(self, fail=False):
        self.fail = fail
        self.deleted = []

    def delete(self, session_id: str, owner_subject=None):
        if self.fail:
            raise SessionRepositoryError("PostgreSQL session repository operation failed.")

        self.deleted.append(session_id)
        return True

    def get(
        self,
        session_id,
        owner_subject=None,
    ):
        if getattr(self, "fail", False):
            raise SessionRepositoryError("PostgreSQL session repository operation failed.")

        return object()


def configure_engine(
    monkeypatch,
    repository,
    memory=None,
    conversation_repository=None,
):
    selected_memory = memory or FakeMemoryStore()

    monkeypatch.setattr(
        engine_module,
        "memory_store",
        selected_memory,
    )
    monkeypatch.setattr(
        engine_module,
        "model_router",
        FakeRouter(),
    )
    monkeypatch.setattr(
        engine_module,
        "llm_gateway",
        FakeGateway(),
    )
    monkeypatch.setattr(
        engine_module,
        "session_repository",
        repository,
    )

    selected_conversation_repository = conversation_repository or FakeConversationRepository()

    monkeypatch.setattr(
        engine_module,
        "conversation_repository",
        selected_conversation_repository,
    )

    return selected_memory


def test_chat_persists_conversation_turn(
    monkeypatch,
):
    session_repository = FakeSessionRepository()
    conversation_repository = FakeConversationRepository()

    configure_engine(
        monkeypatch,
        session_repository,
        conversation_repository=conversation_repository,
    )

    result = AIEngine().chat(
        "hello",
        profile="free",
        session_id="session-1",
        principal=TEST_PRINCIPAL,
    )

    assert result["session_id"] == "session-1"

    assert conversation_repository.persisted == [
        (
            "session-1",
            "free",
            "hello",
            "assistant response",
        )
    ]


def test_chat_wraps_conversation_repository_failure(
    monkeypatch,
):
    session_repository = FakeSessionRepository()
    conversation_repository = FakeConversationRepository(fail=True)

    configure_engine(
        monkeypatch,
        session_repository,
        conversation_repository=conversation_repository,
    )

    with pytest.raises(
        AIEngineDependencyError,
        match="PostgreSQL conversation repository operation failed",
    ):
        AIEngine().chat(
            "hello",
            profile="free",
            session_id="session-1",
            principal=TEST_PRINCIPAL,
        )


def test_clear_session_deletes_metadata(
    monkeypatch,
):
    repository = FakeSessionRepository()
    memory = FakeMemoryStore()

    memory.messages["session-1"] = [
        MemoryMessage(
            role="user",
            content="hello",
        )
    ]

    configure_engine(
        monkeypatch,
        repository,
        memory=memory,
    )

    AIEngine().clear_session("session-1", principal=TEST_PRINCIPAL)

    assert memory.get_messages("session-1") == []

    assert repository.deleted == ["session-1"]


def test_postgres_history_failure_maps_to_dependency_error(
    monkeypatch,
):
    session_repository = FakeSessionRepository()
    conversation_repository = FakeConversationRepository(fail_reads=True)
    memory = FakeMemoryStore()

    configure_engine(
        monkeypatch,
        session_repository,
        memory=memory,
        conversation_repository=conversation_repository,
    )

    with pytest.raises(
        AIEngineDependencyError,
        match="PostgreSQL conversation repository operation failed",
    ):
        AIEngine().get_session_messages("session-1", principal=TEST_PRINCIPAL)


class UnavailableMemoryStore(FakeMemoryStore):
    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
    ):
        raise MemoryStoreError("Redis memory store is unavailable.")

    def replace_messages(
        self,
        session_id: str,
        messages: list[MemoryMessage],
    ):
        raise MemoryStoreError("Redis memory store is unavailable.")

    def clear(
        self,
        session_id: str,
    ):
        raise MemoryStoreError("Redis memory store is unavailable.")


def test_chat_succeeds_when_redis_is_unavailable(
    monkeypatch,
):
    session_repository = FakeSessionRepository()
    conversation_repository = FakeConversationRepository()
    memory = UnavailableMemoryStore()

    configure_engine(
        monkeypatch,
        session_repository,
        memory=memory,
        conversation_repository=conversation_repository,
    )

    result = AIEngine().chat(
        "hello",
        profile="free",
        session_id="session-1",
        principal=TEST_PRINCIPAL,
    )

    assert result == {
        "session_id": "session-1",
        "model": "model-free",
        "response": "assistant response",
    }

    assert conversation_repository.persisted == [
        (
            "session-1",
            "free",
            "hello",
            "assistant response",
        )
    ]
