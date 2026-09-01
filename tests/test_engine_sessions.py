import pytest

import src.core.engine as engine_module
from src.core.engine import (
    AIEngine,
    AIEngineDependencyError,
)
from src.memory.base import MemoryMessage, MemoryStoreError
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

    def replace_messages(
        self,
        session_id: str,
        messages: list[MemoryMessage],
    ):
        self.messages[session_id] = list(messages)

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
    ):
        if self.fail_reads:
            raise SessionRepositoryError(
                "PostgreSQL conversation repository operation failed."
            )

        return self.history[-limit:]

    def persist_turn(
        self,
        session_id: str,
        profile: str,
        user_content: str,
        assistant_content: str,
    ):
        if self.fail:
            raise SessionRepositoryError(
                "PostgreSQL conversation repository operation failed."
            )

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

    selected_conversation_repository = (
        conversation_repository
        or FakeConversationRepository()
    )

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
    conversation_repository = FakeConversationRepository(
        fail=True
    )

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


def test_chat_hydrates_empty_redis_from_postgres(
    monkeypatch,
):
    session_repository = FakeSessionRepository()
    conversation_repository = FakeConversationRepository()
    memory = FakeMemoryStore()

    conversation_repository.history = [
        MemoryMessage(
            role="user",
            content="previous question",
        ),
        MemoryMessage(
            role="assistant",
            content="previous answer",
        ),
    ]

    configure_engine(
        monkeypatch,
        session_repository,
        memory=memory,
        conversation_repository=conversation_repository,
    )

    AIEngine().chat(
        "new question",
        profile="free",
        session_id="session-1",
    )

    messages = memory.get_messages(
        "session-1",
        limit=20,
    )

    assert [
        (message.role, message.content)
        for message in messages
    ] == [
        ("user", "previous question"),
        ("assistant", "previous answer"),
        ("user", "new question"),
        ("assistant", "assistant response"),
    ]


def test_get_session_messages_hydrates_from_postgres(
    monkeypatch,
):
    session_repository = FakeSessionRepository()
    conversation_repository = FakeConversationRepository()
    memory = FakeMemoryStore()

    conversation_repository.history = [
        MemoryMessage(
            role="user",
            content="persistent question",
        ),
        MemoryMessage(
            role="assistant",
            content="persistent answer",
        ),
    ]

    configure_engine(
        monkeypatch,
        session_repository,
        memory=memory,
        conversation_repository=conversation_repository,
    )

    result = AIEngine().get_session_messages(
        "session-1"
    )

    assert result == [
        {
            "role": "user",
            "content": "persistent question",
        },
        {
            "role": "assistant",
            "content": "persistent answer",
        },
    ]

    assert len(
        memory.get_messages(
            "session-1",
            limit=20,
        )
    ) == 2


def test_postgres_history_failure_maps_to_dependency_error(
    monkeypatch,
):
    session_repository = FakeSessionRepository()
    conversation_repository = FakeConversationRepository(
        fail_reads=True
    )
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
        AIEngine().get_session_messages(
            "session-1"
        )



class UnavailableMemoryStore(FakeMemoryStore):
    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
    ):
        raise MemoryStoreError(
            "Redis memory store is unavailable."
        )

    def replace_messages(
        self,
        session_id: str,
        messages: list[MemoryMessage],
    ):
        raise MemoryStoreError(
            "Redis memory store is unavailable."
        )


    def clear(
        self,
        session_id: str,
    ):
        raise MemoryStoreError(
            "Redis memory store is unavailable."
        )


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


def test_session_read_uses_postgres_when_redis_is_unavailable(
    monkeypatch,
):
    session_repository = FakeSessionRepository()
    conversation_repository = FakeConversationRepository()
    memory = UnavailableMemoryStore()

    conversation_repository.history = [
        MemoryMessage(
            role="user",
            content="persistent question",
        ),
        MemoryMessage(
            role="assistant",
            content="persistent answer",
        ),
    ]

    configure_engine(
        monkeypatch,
        session_repository,
        memory=memory,
        conversation_repository=conversation_repository,
    )

    result = AIEngine().get_session_messages(
        "session-1"
    )

    assert result == [
        {
            "role": "user",
            "content": "persistent question",
        },
        {
            "role": "assistant",
            "content": "persistent answer",
        },
    ]


def test_postgres_failure_does_not_update_cache(
    monkeypatch,
):
    session_repository = FakeSessionRepository()
    conversation_repository = FakeConversationRepository(
        fail=True
    )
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
        AIEngine().chat(
            "hello",
            profile="free",
            session_id="session-1",
        )

    assert memory.get_messages(
        "session-1",
        limit=20,
    ) == []


def test_stale_redis_cache_is_refreshed_from_postgres(
    monkeypatch,
):
    session_repository = FakeSessionRepository()
    conversation_repository = FakeConversationRepository()
    memory = FakeMemoryStore()

    memory.messages["session-1"] = [
        MemoryMessage(
            role="user",
            content="old question",
        ),
        MemoryMessage(
            role="assistant",
            content="old answer",
        ),
    ]

    conversation_repository.history = [
        MemoryMessage(
            role="user",
            content="old question",
        ),
        MemoryMessage(
            role="assistant",
            content="old answer",
        ),
        MemoryMessage(
            role="user",
            content="outage question",
        ),
        MemoryMessage(
            role="assistant",
            content="outage answer",
        ),
    ]

    configure_engine(
        monkeypatch,
        session_repository,
        memory=memory,
        conversation_repository=conversation_repository,
    )

    result = AIEngine().get_session_messages(
        "session-1"
    )

    assert result == [
        {
            "role": "user",
            "content": "old question",
        },
        {
            "role": "assistant",
            "content": "old answer",
        },
        {
            "role": "user",
            "content": "outage question",
        },
        {
            "role": "assistant",
            "content": "outage answer",
        },
    ]

    cached = memory.get_messages(
        "session-1",
        limit=20,
    )

    assert [
        (message.role, message.content)
        for message in cached
    ] == [
        ("user", "old question"),
        ("assistant", "old answer"),
        ("user", "outage question"),
        ("assistant", "outage answer"),
    ]


def test_clear_session_succeeds_when_redis_is_unavailable(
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

    AIEngine().clear_session(
        "session-1"
    )

    assert session_repository.deleted == [
        "session-1"
    ]


def test_clear_session_does_not_clear_cache_when_postgres_fails(
    monkeypatch,
):
    session_repository = FakeSessionRepository(
        fail=True
    )
    conversation_repository = FakeConversationRepository()
    memory = FakeMemoryStore()

    memory.messages["session-1"] = [
        MemoryMessage(
            role="user",
            content="cached question",
        ),
        MemoryMessage(
            role="assistant",
            content="cached answer",
        ),
    ]

    configure_engine(
        monkeypatch,
        session_repository,
        memory=memory,
        conversation_repository=conversation_repository,
    )

    with pytest.raises(
        AIEngineDependencyError,
        match="PostgreSQL session repository operation failed",
    ):
        AIEngine().clear_session(
            "session-1"
        )

    assert [
        (message.role, message.content)
        for message in memory.get_messages(
            "session-1",
            limit=20,
        )
    ] == [
        ("user", "cached question"),
        ("assistant", "cached answer"),
    ]
