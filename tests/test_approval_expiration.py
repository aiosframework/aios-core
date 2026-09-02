from datetime import UTC, datetime

import pytest

import src.approvals.postgres_repository as repository_module
from src.approvals.base import (
    ApprovalStatus,
    ApprovalValidationError,
    fingerprint_tool_arguments,
)
from src.approvals.postgres_repository import (
    PostgresApprovalRepository,
)
from src.core.settings import settings


class FakeCursor:
    def __init__(
        self,
        row,
    ):
        self.row = row
        self.executions = []

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc,
        traceback,
    ):
        return False

    def execute(
        self,
        query,
        params=None,
    ):
        self.executions.append(
            (
                query,
                params,
            )
        )

    def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(
        self,
        cursor,
    ):
        self.fake_cursor = cursor

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc,
        traceback,
    ):
        return False

    def cursor(
        self,
        row_factory=None,
    ):
        return self.fake_cursor


def make_repository(
    *,
    ttl_seconds=900,
):
    return PostgresApprovalRepository(
        host="localhost",
        port=5432,
        dbname="aios",
        user="aios",
        password="secret",
        ttl_seconds=ttl_seconds,
    )


def row(
    *,
    status="pending",
):
    now = datetime.now(UTC)

    return {
        "approval_id": ("11111111-1111-1111-1111-111111111111"),
        "requester_subject": "requester",
        "tool_name": "calculator",
        "arguments_sha256": (
            fingerprint_tool_arguments(
                {
                    "a": 1,
                }
            )
        ),
        "session_id": "session-1",
        "status": status,
        "decided_by_subject": (None if status == "pending" else "approver"),
        "created_at": now,
        "expires_at": now,
        "decided_at": (None if status == "pending" else now),
        "consumed_at": None,
    }


def install_cursor(
    monkeypatch,
    value,
):
    cursor = FakeCursor(value)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: FakeConnection(cursor),
    )

    return cursor


def test_default_approval_ttl_is_positive():
    assert settings.APPROVAL_TTL_SECONDS > 0


@pytest.mark.parametrize(
    "ttl_seconds",
    [
        0,
        -1,
        True,
    ],
)
def test_repository_rejects_invalid_ttl(
    ttl_seconds,
):
    with pytest.raises(
        ApprovalValidationError,
        match="greater than zero",
    ):
        make_repository(ttl_seconds=ttl_seconds)


def test_create_uses_database_clock_and_configured_ttl(
    monkeypatch,
):
    cursor = install_cursor(
        monkeypatch,
        row(),
    )

    make_repository(ttl_seconds=37).create(
        requester_subject="requester",
        tool_name="calculator",
        arguments={
            "a": 1,
        },
        session_id="session-1",
    )

    query, params = cursor.executions[0]

    assert "CURRENT_TIMESTAMP" in query

    assert "INTERVAL '1 second'" in query

    assert params[-1] == 37


def test_decision_query_requires_unexpired_pending(
    monkeypatch,
):
    cursor = install_cursor(
        monkeypatch,
        row(status="approved"),
    )

    make_repository().approve(
        approval_id=("11111111-1111-1111-1111-111111111111"),
        decided_by_subject="approver",
    )

    query, _ = cursor.executions[0]

    assert "status = 'pending'" in query

    assert "expires_at" in query

    assert "> CURRENT_TIMESTAMP" in query


def test_consume_query_requires_unexpired_approval(
    monkeypatch,
):
    cursor = install_cursor(
        monkeypatch,
        row(status="consumed"),
    )

    make_repository().consume(
        approval_id=("11111111-1111-1111-1111-111111111111"),
        requester_subject="requester",
        tool_name="calculator",
        arguments={
            "a": 1,
        },
        session_id="session-1",
    )

    query, _ = cursor.executions[0]

    assert "status = 'approved'" in query

    assert "expires_at" in query

    assert "> CURRENT_TIMESTAMP" in query


def test_returned_record_contains_expiry(
    monkeypatch,
):
    cursor = install_cursor(
        monkeypatch,
        row(),
    )

    record = make_repository().create(
        requester_subject="requester",
        tool_name="calculator",
        arguments={
            "a": 1,
        },
        session_id="session-1",
    )

    assert record.expires_at == (cursor.row["expires_at"])

    assert record.status is ApprovalStatus.PENDING
