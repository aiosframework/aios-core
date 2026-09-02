import pytest

from src.memory.base import MemoryMessage, MemoryStoreError
from src.sessions.base import SessionRepositoryError
from src.sessions.conversation_service import (
    ConversationService,
    ConversationServiceError,
)

OWNER_SUBJECT = "test-operator"


class FakeMemoryStore:
    def __init__(
        self,
        fail_reads: bool = False,
        fail_replaces: bool = False,
        fail_clear: bool = False,
    ):
        self.messages = {}
        self.fail_reads = fail_reads
        self.fail_replaces = fail_replaces
        self.fail_clear = fail_clear

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
    ):
        session_id = self._canonical_session_id(session_id)
        if self.fail_reads:
            raise MemoryStoreError("Redis memory store is unavailable.")

        return self.messages.get(
            session_id,
            [],
        )[-limit:]

    def replace_messages(
        self,
        session_id: str,
        messages: list[MemoryMessage],
    ):
        session_id = self._canonical_session_id(session_id)
        if self.fail_replaces:
            raise MemoryStoreError("Redis memory store is unavailable.")

        self.messages[session_id] = list(messages)

    def clear(
        self,
        session_id: str,
    ):
        session_id = self._canonical_session_id(session_id)
        if self.fail_clear:
            raise MemoryStoreError("Redis memory store is unavailable.")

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


class FakeConversationRepository:
    def __init__(
        self,
        fail_reads: bool = False,
        fail_writes: bool = False,
    ):
        self.fail_reads = fail_reads
        self.fail_writes = fail_writes
        self.history = []
        self.persisted = []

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
        if self.fail_writes:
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
    def __init__(
        self,
        fail: bool = False,
    ):
        self.fail = fail
        self.deleted = []

    def delete(
        self,
        session_id: str,
        owner_subject=None,
    ):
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


def build_service(
    memory=None,
    conversation_repository=None,
    session_repository=None,
    max_messages: int = 20,
):
    return ConversationService(
        memory_store=memory or FakeMemoryStore(),
        conversation_repository=(conversation_repository or FakeConversationRepository()),
        session_repository=(session_repository or FakeSessionRepository()),
        max_messages=max_messages,
    )


def test_load_history_hydrates_empty_cache_from_postgres():
    memory = FakeMemoryStore()
    repository = FakeConversationRepository()

    repository.history = [
        MemoryMessage(
            role="user",
            content="persistent question",
        ),
        MemoryMessage(
            role="assistant",
            content="persistent answer",
        ),
    ]

    service = build_service(
        memory=memory,
        conversation_repository=repository,
    )

    result = service.load_history("session-1", owner_subject=OWNER_SUBJECT)

    assert result == repository.history
    assert memory.get_messages("session-1") == repository.history


def test_load_history_uses_postgres_when_redis_is_unavailable():
    memory = FakeMemoryStore(
        fail_reads=True,
        fail_replaces=True,
    )
    repository = FakeConversationRepository()

    repository.history = [
        MemoryMessage(
            role="user",
            content="persistent question",
        ),
        MemoryMessage(
            role="assistant",
            content="persistent answer",
        ),
    ]

    service = build_service(
        memory=memory,
        conversation_repository=repository,
    )

    assert service.load_history("session-1", owner_subject=OWNER_SUBJECT) == repository.history


def test_load_history_refreshes_stale_cache():
    memory = FakeMemoryStore()
    repository = FakeConversationRepository()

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

    repository.history = [
        *memory.messages["session-1"],
        MemoryMessage(
            role="user",
            content="outage question",
        ),
        MemoryMessage(
            role="assistant",
            content="outage answer",
        ),
    ]

    service = build_service(
        memory=memory,
        conversation_repository=repository,
    )

    assert service.load_history("session-1", owner_subject=OWNER_SUBJECT) == repository.history

    assert memory.get_messages("session-1") == repository.history


def test_load_history_wraps_postgres_failure():
    repository = FakeConversationRepository(fail_reads=True)

    service = build_service(
        conversation_repository=repository,
    )

    with pytest.raises(
        ConversationServiceError,
        match="PostgreSQL conversation repository operation failed",
    ):
        service.load_history("session-1", owner_subject=OWNER_SUBJECT)


def test_persist_turn_commits_postgres_then_refreshes_cache():
    memory = FakeMemoryStore()
    repository = FakeConversationRepository()

    history = [
        MemoryMessage(
            role="user",
            content="previous question",
        ),
        MemoryMessage(
            role="assistant",
            content="previous answer",
        ),
    ]

    service = build_service(
        memory=memory,
        conversation_repository=repository,
    )

    service.persist_turn(
        session_id="session-1",
        profile="free",
        user_content="new question",
        assistant_content="new answer",
        history=history,
        owner_subject=OWNER_SUBJECT,
    )

    assert repository.persisted == [
        (
            "session-1",
            "free",
            "new question",
            "new answer",
        )
    ]

    assert memory.get_messages("session-1") == [
        *history,
        MemoryMessage(
            role="user",
            content="new question",
        ),
        MemoryMessage(
            role="assistant",
            content="new answer",
        ),
    ]


def test_persist_turn_postgres_failure_does_not_update_cache():
    memory = FakeMemoryStore()
    repository = FakeConversationRepository(fail_writes=True)

    cached = [
        MemoryMessage(
            role="user",
            content="cached question",
        ),
    ]

    memory.messages["session-1"] = list(cached)

    service = build_service(
        memory=memory,
        conversation_repository=repository,
    )

    with pytest.raises(
        ConversationServiceError,
        match="PostgreSQL conversation repository operation failed",
    ):
        service.persist_turn(
            session_id="session-1",
            profile="free",
            user_content="new question",
            assistant_content="new answer",
            history=cached,
            owner_subject=OWNER_SUBJECT,
        )

    assert memory.get_messages("session-1") == cached


def test_clear_session_succeeds_when_redis_is_unavailable():
    memory = FakeMemoryStore(fail_clear=True)
    repository = FakeSessionRepository()

    service = build_service(
        memory=memory,
        session_repository=repository,
    )

    service.clear_session("session-1", owner_subject=OWNER_SUBJECT)

    assert repository.deleted == ["session-1"]


def test_clear_session_postgres_failure_does_not_clear_cache():
    memory = FakeMemoryStore()
    repository = FakeSessionRepository(fail=True)

    cached = [
        MemoryMessage(
            role="user",
            content="cached question",
        ),
    ]

    memory.messages["session-1"] = list(cached)

    service = build_service(
        memory=memory,
        session_repository=repository,
    )

    with pytest.raises(
        ConversationServiceError,
        match="PostgreSQL session repository operation failed",
    ):
        service.clear_session("session-1", owner_subject=OWNER_SUBJECT)

    assert memory.get_messages("session-1") == cached
