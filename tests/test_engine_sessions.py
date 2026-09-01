import pytest

import src.core.engine as engine_module
from src.core.engine import (
    AIEngine,
    AIEngineDependencyError,
)
from src.memory.base import MemoryMessage
from src.sessions.base import SessionRepositoryError


class FakeMemoryStore:
    def __init__(self):
        self.messages = {}

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
    ):
        return self.messages.get(session_id, [])[-limit:]

    def append_message(
        self,
        session_id: str,
        message: MemoryMessage,
    ):
        self.messages.setdefault(
            session_id,
            [],
        ).append(message)

    def clear(self, session_id: str):
        self.messages.pop(session_id, None)


class FakeRouter:
    def select(self, profile: str):
        return f"model-{profile}"


class FakeGateway:
    def chat(self, messages, model=None):
        return {
            "model": model,
            "response": "assistant response",
        }


class FakeSessionRepository:
    def __init__(self, fail=False):
        self.fail = fail
        self.recorded = []
        self.deleted = []

    def record_turn(
        self,
        session_id: str,
        profile: str,
        message_increment: int = 2,
    ):
        if self.fail:
            raise SessionRepositoryError(
                "PostgreSQL session repository operation failed."
            )

        self.recorded.append(
            (
                session_id,
                profile,
                message_increment,
            )
        )

    def delete(self, session_id: str):
        if self.fail:
            raise SessionRepositoryError(
                "PostgreSQL session repository operation failed."
            )

        self.deleted.append(session_id)
        return True


def configure_engine(
    monkeypatch,
    repository,
    memory=None,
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

    return selected_memory


def test_chat_records_session_metadata(
    monkeypatch,
):
    repository = FakeSessionRepository()

    configure_engine(
        monkeypatch,
        repository,
    )

    result = AIEngine().chat(
        "hello",
        profile="free",
        session_id="session-1",
    )

    assert result["session_id"] == "session-1"
    assert repository.recorded == [
        (
            "session-1",
            "free",
            2,
        )
    ]


def test_chat_wraps_session_repository_failure(
    monkeypatch,
):
    repository = FakeSessionRepository(
        fail=True
    )

    configure_engine(
        monkeypatch,
        repository,
    )

    with pytest.raises(
        AIEngineDependencyError,
        match="PostgreSQL session repository operation failed",
    ):
        AIEngine().chat(
            "hello",
            profile="free",
            session_id="session-1",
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

    AIEngine().clear_session("session-1")

    assert memory.get_messages(
        "session-1"
    ) == []

    assert repository.deleted == [
        "session-1"
    ]
