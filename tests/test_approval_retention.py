import pytest

import src.approvals.postgres_repository as repository_module
from src.approvals.base import (
    ApprovalValidationError,
)
from src.approvals.postgres_repository import (
    PostgresApprovalRepository,
)
from src.core.settings import settings


class FakeCursor:
    def __init__(
        self,
        rows=None,
    ):
        self.rows = [] if rows is None else rows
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


def install_cursor(
    monkeypatch,
    rows=None,
):
    cursor = FakeCursor(rows)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: FakeConnection(cursor),
    )

    return cursor


def test_default_retention_is_positive():
    assert settings.APPROVAL_RETENTION_SECONDS > 0


@pytest.mark.parametrize(
    "retention_seconds",
    [
        0,
        -1,
        True,
    ],
)
def test_invalid_retention_is_rejected(
    retention_seconds,
):
    with pytest.raises(
        ApprovalValidationError,
        match="greater than zero",
    ):
        repository().purge_terminal(retention_seconds=(retention_seconds))


def test_cleanup_targets_only_terminal_or_expired(
    monkeypatch,
):
    cursor = install_cursor(
        monkeypatch,
        rows=[
            {"approval_id": "a"},
            {"approval_id": "b"},
        ],
    )

    deleted = repository().purge_terminal(retention_seconds=3600)

    query, params = cursor.executions[0]

    assert "status = 'consumed'" in query

    assert "status = 'rejected'" in query

    assert "status IN (" in query

    assert "'pending'" in query

    assert "'approved'" in query

    assert "consumed_at" in query

    assert "decided_at" in query

    assert "expires_at" in query

    assert "CURRENT_TIMESTAMP" in query

    assert "RETURNING approval_id" in query

    assert params == (
        3600,
        3600,
        3600,
    )

    assert deleted == 2


def test_cleanup_does_not_use_sensitive_fields(
    monkeypatch,
):
    cursor = install_cursor(monkeypatch)

    repository().purge_terminal(retention_seconds=3600)

    query, _ = cursor.executions[0]

    for forbidden in (
        "arguments_sha256",
        "arguments",
        "prompt",
        "context",
    ):
        assert forbidden not in query
