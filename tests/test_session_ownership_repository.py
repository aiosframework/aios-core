from datetime import UTC, datetime

import pytest

import src.sessions.postgres_conversation_repository as conversation_module
import src.sessions.postgres_repository as session_module
from src.sessions.base import SessionOwnershipError
from src.sessions.postgres_conversation_repository import (
    PostgresConversationRepository,
)
from src.sessions.postgres_repository import (
    PostgresSessionRepository,
)


class FakeCursor:
    def __init__(
        self,
        fetchone_values=None,
        fetchall_value=None,
    ):
        self.fetchone_values = list(fetchone_values or [])
        self.fetchall_value = list(fetchall_value or [])
        self.executions = []

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        return False

    def execute(
        self,
        query,
        params=None,
    ):
        self.executions.append((query, params))

    def fetchone(self):
        if not self.fetchone_values:
            return None

        return self.fetchone_values.pop(0)

    def fetchall(self):
        return list(self.fetchall_value)


class FakeConnection:
    def __init__(self, cursor):
        self.fake_cursor = cursor

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        return False

    def cursor(self, row_factory=None):
        return self.fake_cursor


def metadata_row(owner_subject="trusted-user"):
    timestamp = datetime.now(UTC)

    return {
        "session_id": "session-1",
        "profile": "free",
        "message_count": 2,
        "created_at": timestamp,
        "updated_at": timestamp,
        "owner_subject": owner_subject,
    }


def session_repository():
    return PostgresSessionRepository(
        host="localhost",
        port=5432,
        dbname="aios",
        user="aios",
        password="secret",
    )


def conversation_repository():
    return PostgresConversationRepository(
        host="localhost",
        port=5432,
        dbname="aios",
        user="aios",
        password="secret",
    )


def test_owned_session_upsert_is_atomic(
    monkeypatch,
):
    cursor = FakeCursor(
        fetchone_values=[
            metadata_row(),
        ]
    )

    monkeypatch.setattr(
        session_module.psycopg,
        "connect",
        lambda **_: FakeConnection(cursor),
    )

    result = session_repository().record_turn(
        "session-1",
        "free",
        owner_subject="trusted-user",
    )

    query, params = cursor.executions[0]

    assert "aios_sessions.owner_subject" in query
    assert "= EXCLUDED.owner_subject" in query
    assert params == (
        "session-1",
        "free",
        2,
        "trusted-user",
    )
    assert result.owner_subject == "trusted-user"


def test_owned_session_upsert_rejects_conflict(
    monkeypatch,
):
    cursor = FakeCursor(fetchone_values=[None])

    monkeypatch.setattr(
        session_module.psycopg,
        "connect",
        lambda **_: FakeConnection(cursor),
    )

    with pytest.raises(
        SessionOwnershipError,
        match="not owned",
    ):
        session_repository().record_turn(
            "session-1",
            "free",
            owner_subject="foreign-user",
        )


def test_conversation_rejects_owner_before_messages(
    monkeypatch,
):
    cursor = FakeCursor(fetchone_values=[None])

    monkeypatch.setattr(
        conversation_module.psycopg,
        "connect",
        lambda **_: FakeConnection(cursor),
    )

    with pytest.raises(
        SessionOwnershipError,
        match="not owned",
    ):
        conversation_repository().persist_turn(
            session_id="session-1",
            profile="free",
            user_content="hello",
            assistant_content="world",
            owner_subject="foreign-user",
        )

    assert len(cursor.executions) == 1

    query, params = cursor.executions[0]

    assert "aios_sessions.owner_subject" in query
    assert params == (
        "session-1",
        "free",
        "foreign-user",
    )


def test_message_read_is_owner_scoped(
    monkeypatch,
):
    cursor = FakeCursor(fetchall_value=[])

    monkeypatch.setattr(
        conversation_module.psycopg,
        "connect",
        lambda **_: FakeConnection(cursor),
    )

    result = conversation_repository().get_messages(
        "session-1",
        owner_subject="trusted-user",
    )

    query, params = cursor.executions[0]

    assert result == []
    assert "sessions.owner_subject = %s" in query
    assert params == (
        "session-1",
        "trusted-user",
        20,
    )
