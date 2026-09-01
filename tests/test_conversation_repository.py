from datetime import UTC, datetime

import psycopg
import pytest

import src.sessions.postgres_conversation_repository as repository_module
from src.sessions.base import SessionRepositoryError
from src.sessions.postgres_conversation_repository import (
    PostgresConversationRepository,
)


class FakeCursor:
    def __init__(
        self,
        fetchone_values=None,
        fetchall_value=None,
    ):
        self.fetchone_values = list(
            fetchone_values or []
        )
        self.fetchall_value = (
            fetchall_value or []
        )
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
        self.executions.append(
            (query, params)
        )

    def fetchone(self):
        if not self.fetchone_values:
            return None

        return self.fetchone_values.pop(0)

    def fetchall(self):
        return self.fetchall_value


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


def make_repository():
    return PostgresConversationRepository(
        host="localhost",
        port=5432,
        dbname="aios",
        user="aios",
        password="test-password",
    )


def metadata_row():
    now = datetime.now(UTC)

    return {
        "session_id": "session-1",
        "profile": "free",
        "message_count": 2,
        "created_at": now,
        "updated_at": now,
    }


def test_persist_turn_writes_session_and_messages(
    monkeypatch,
):
    cursor = FakeCursor(
        fetchone_values=[metadata_row()]
    )
    connection = FakeConnection(cursor)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: connection,
    )

    result = make_repository().persist_turn(
        "session-1",
        "free",
        "hello",
        "hi",
    )

    assert result.session_id == "session-1"
    assert result.message_count == 2

    assert len(cursor.executions) == 2

    session_query, session_params = (
        cursor.executions[0]
    )
    messages_query, messages_params = (
        cursor.executions[1]
    )

    assert "ON CONFLICT (session_id)" in session_query
    assert session_params == (
        "session-1",
        "free",
    )

    assert "INSERT INTO aios_messages" in messages_query
    assert messages_params == (
        "session-1",
        "hello",
        "session-1",
        "hi",
    )


def test_get_messages_returns_chronological_rows(
    monkeypatch,
):
    now = datetime.now(UTC)

    cursor = FakeCursor(
        fetchall_value=[
            {
                "id": 1,
                "session_id": "session-1",
                "role": "user",
                "content": "hello",
                "created_at": now,
            },
            {
                "id": 2,
                "session_id": "session-1",
                "role": "assistant",
                "content": "hi",
                "created_at": now,
            },
        ]
    )
    connection = FakeConnection(cursor)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: connection,
    )

    result = make_repository().get_messages(
        "session-1",
        limit=20,
    )

    assert [
        (message.role, message.content)
        for message in result
    ] == [
        ("user", "hello"),
        ("assistant", "hi"),
    ]

    query, params = cursor.executions[0]

    assert "ORDER BY id DESC" in query
    assert "ORDER BY id ASC" in query
    assert params == (
        "session-1",
        20,
    )


def test_get_messages_rejects_invalid_limit():
    with pytest.raises(
        ValueError,
        match="limit must be greater than zero",
    ):
        make_repository().get_messages(
            "session-1",
            limit=0,
        )


def test_repository_wraps_postgres_failure(
    monkeypatch,
):
    def fail_connect(**kwargs):
        raise psycopg.OperationalError(
            "postgres unavailable"
        )

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        fail_connect,
    )

    with pytest.raises(
        SessionRepositoryError,
        match="conversation repository operation failed",
    ):
        make_repository().persist_turn(
            "session-1",
            "free",
            "hello",
            "hi",
        )


def test_persist_turn_requires_session_metadata(
    monkeypatch,
):
    cursor = FakeCursor(
        fetchone_values=[]
    )
    connection = FakeConnection(cursor)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: connection,
    )

    with pytest.raises(
        SessionRepositoryError,
        match="did not return session metadata",
    ):
        make_repository().persist_turn(
            "session-1",
            "free",
            "hello",
            "hi",
        )
