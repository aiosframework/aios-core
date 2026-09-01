from datetime import UTC, datetime

import psycopg
import pytest

import src.sessions.postgres_repository as repository_module
from src.sessions.base import SessionRepositoryError
from src.sessions.postgres_repository import (
    PostgresSessionRepository,
)


class FakeCursor:
    def __init__(self, row=None):
        self.row = row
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

    def execute(self, query, params=None):
        self.executions.append(
            (query, params)
        )

    def fetchone(self):
        return self.row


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
    return PostgresSessionRepository(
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


def test_record_turn_upserts_session(monkeypatch):
    cursor = FakeCursor(metadata_row())
    connection = FakeConnection(cursor)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: connection,
    )

    result = make_repository().record_turn(
        "session-1",
        "free",
    )

    assert result.session_id == "session-1"
    assert result.profile == "free"
    assert result.message_count == 2

    query, params = cursor.executions[0]

    assert "ON CONFLICT (session_id)" in query
    assert params == (
        "session-1",
        "free",
        2,
    )


def test_get_returns_session(monkeypatch):
    cursor = FakeCursor(metadata_row())
    connection = FakeConnection(cursor)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: connection,
    )

    result = make_repository().get("session-1")

    assert result is not None
    assert result.session_id == "session-1"
    assert result.message_count == 2


def test_get_returns_none_for_missing_session(
    monkeypatch,
):
    cursor = FakeCursor(None)
    connection = FakeConnection(cursor)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: connection,
    )

    assert make_repository().get("missing") is None


def test_delete_returns_true_when_session_exists(
    monkeypatch,
):
    cursor = FakeCursor(
        {"session_id": "session-1"}
    )
    connection = FakeConnection(cursor)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: connection,
    )

    assert make_repository().delete(
        "session-1"
    ) is True


def test_repository_wraps_postgres_errors(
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
        match="session repository operation failed",
    ):
        make_repository().get("session-1")


def test_record_turn_rejects_invalid_increment():
    with pytest.raises(
        ValueError,
        match="message_increment",
    ):
        make_repository().record_turn(
            "session-1",
            "free",
            message_increment=0,
        )
