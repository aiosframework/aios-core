from datetime import UTC, datetime

import pytest

import src.approvals.postgres_repository as repository_module
from src.approvals.base import (
    ApprovalAuditStatus,
    ApprovalValidationError,
)
from src.approvals.postgres_repository import (
    PostgresApprovalRepository,
)


class FakeCursor:
    def __init__(
        self,
        rows,
    ):
        self.rows = rows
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

    def fetchall(self):
        return self.rows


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


def repository():
    return PostgresApprovalRepository(
        host="localhost",
        port=5432,
        dbname="aios",
        user="aios",
        password="secret",
    )


def audit_row(
    *,
    effective_status="pending",
):
    now = datetime.now(UTC)

    return {
        "approval_id": ("11111111-1111-1111-1111-111111111111"),
        "requester_subject": ("requester"),
        "tool_name": "calculator",
        "session_id": "session-1",
        "effective_status": (effective_status),
        "decided_by_subject": None,
        "created_at": now,
        "expires_at": now,
        "decided_at": None,
        "consumed_at": None,
    }


def install_cursor(
    monkeypatch,
    rows,
):
    cursor = FakeCursor(rows)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: FakeConnection(cursor),
    )

    return cursor


def test_audit_query_excludes_argument_fingerprint(
    monkeypatch,
):
    cursor = install_cursor(
        monkeypatch,
        [
            audit_row(),
        ],
    )

    records = repository().list_recent(limit=25)

    query, params = cursor.executions[0]

    assert "arguments_sha256" not in query

    assert "arguments" not in query
    assert "prompt" not in query

    assert "CURRENT_TIMESTAMP" in query

    assert "THEN 'expired'" in query

    assert params == (25,)
    assert len(records) == 1

    assert not hasattr(
        records[0],
        "arguments_sha256",
    )


def test_expired_projection_is_effective_status(
    monkeypatch,
):
    install_cursor(
        monkeypatch,
        [
            audit_row(effective_status="expired"),
        ],
    )

    record = repository().list_recent()[0]

    assert record.status is ApprovalAuditStatus.EXPIRED


@pytest.mark.parametrize(
    "limit",
    [
        0,
        -1,
        201,
        True,
    ],
)
def test_audit_limit_is_bounded(
    limit,
):
    with pytest.raises(
        ApprovalValidationError,
        match="between 1 and 200",
    ):
        repository().list_recent(limit=limit)
