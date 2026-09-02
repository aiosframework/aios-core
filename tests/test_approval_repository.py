from datetime import (
    UTC,
    datetime,
)
from uuid import uuid4

import pytest

import src.approvals.postgres_repository as repository_module
from src.approvals.base import (
    ApprovalConsumptionError,
    ApprovalDecisionError,
    ApprovalStatus,
    fingerprint_tool_arguments,
)
from src.approvals.postgres_repository import (
    PostgresApprovalRepository,
)


def approval_row(
    *,
    approval_id=None,
    status="pending",
    requester_subject="requester",
    tool_name="calculator",
    arguments_sha256=None,
    session_id="session-1",
    decided_by_subject=None,
    decided_at=None,
    consumed_at=None,
):
    if approval_id is None:
        approval_id = str(uuid4())

    if arguments_sha256 is None:
        arguments_sha256 = fingerprint_tool_arguments(
            {
                "a": 1,
                "b": 2,
            }
        )

    now = datetime.now(UTC)

    return {
        "approval_id": approval_id,
        "requester_subject": (requester_subject),
        "tool_name": tool_name,
        "arguments_sha256": (arguments_sha256),
        "session_id": session_id,
        "status": status,
        "decided_by_subject": (decided_by_subject),
        "created_at": now,
        "expires_at": now,
        "decided_at": decided_at,
        "consumed_at": consumed_at,
    }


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
    row,
):
    cursor = FakeCursor(row)

    monkeypatch.setattr(
        repository_module.psycopg,
        "connect",
        lambda **kwargs: FakeConnection(cursor),
    )

    return cursor


def test_argument_fingerprint_is_stable_for_key_order():
    left = fingerprint_tool_arguments(
        {
            "operation": "add",
            "a": 1,
            "b": [
                2,
                {
                    "x": True,
                },
            ],
        }
    )

    right = fingerprint_tool_arguments(
        {
            "b": [
                2,
                {
                    "x": True,
                },
            ],
            "a": 1,
            "operation": "add",
        }
    )

    assert left == right
    assert len(left) == 64


def test_argument_fingerprint_changes_with_content():
    first = fingerprint_tool_arguments(
        {
            "value": 1,
        }
    )

    second = fingerprint_tool_arguments(
        {
            "value": 2,
        }
    )

    assert first != second


def test_create_stores_only_argument_fingerprint(
    monkeypatch,
):
    row = approval_row(
        arguments_sha256=(fingerprint_tool_arguments({"secret": ("do-not-store")})),
    )

    cursor = install_cursor(
        monkeypatch,
        row,
    )

    result = repository().create(
        requester_subject=" requester ",
        tool_name=" Calculator ",
        arguments={
            "secret": "do-not-store",
        },
        session_id=" session-1 ",
    )

    query, params = cursor.executions[0]

    assert result.status is (ApprovalStatus.PENDING)

    assert "arguments_sha256" in query

    assert "expires_at" in query

    assert "CURRENT_TIMESTAMP" in query

    assert "INTERVAL '1 second'" in query

    assert "do-not-store" not in query

    assert "do-not-store" not in repr(params)

    assert params[1:] == (
        "requester",
        "calculator",
        fingerprint_tool_arguments({"secret": ("do-not-store")}),
        "session-1",
        900,
    )


def test_approve_is_atomic_pending_transition(
    monkeypatch,
):
    approval_id = str(uuid4())

    row = approval_row(
        approval_id=approval_id,
        status="approved",
        decided_by_subject="approver",
        decided_at=datetime.now(UTC),
    )

    cursor = install_cursor(
        monkeypatch,
        row,
    )

    result = repository().approve(
        approval_id=approval_id,
        decided_by_subject=" approver ",
    )

    query, params = cursor.executions[0]

    assert "status = 'pending'" in query

    assert params == (
        "approved",
        "approver",
        approval_id,
    )

    assert result.status is (ApprovalStatus.APPROVED)


def test_reject_is_atomic_pending_transition(
    monkeypatch,
):
    approval_id = str(uuid4())

    row = approval_row(
        approval_id=approval_id,
        status="rejected",
        decided_by_subject="approver",
        decided_at=datetime.now(UTC),
    )

    cursor = install_cursor(
        monkeypatch,
        row,
    )

    result = repository().reject(
        approval_id=approval_id,
        decided_by_subject="approver",
    )

    query, params = cursor.executions[0]

    assert "status = 'pending'" in query

    assert params == (
        "rejected",
        "approver",
        approval_id,
    )

    assert result.status is (ApprovalStatus.REJECTED)


def test_decision_denies_when_not_pending(
    monkeypatch,
):
    approval_id = str(uuid4())

    install_cursor(
        monkeypatch,
        None,
    )

    with pytest.raises(
        ApprovalDecisionError,
        match="not available",
    ):
        repository().approve(
            approval_id=approval_id,
            decided_by_subject="approver",
        )


def test_consume_is_atomic_and_exactly_bound(
    monkeypatch,
):
    approval_id = str(uuid4())

    arguments = {
        "operation": "add",
        "a": 1,
        "b": 2,
    }

    row = approval_row(
        approval_id=approval_id,
        status="consumed",
        arguments_sha256=(fingerprint_tool_arguments(arguments)),
        decided_by_subject="approver",
        decided_at=datetime.now(UTC),
        consumed_at=datetime.now(UTC),
    )

    cursor = install_cursor(
        monkeypatch,
        row,
    )

    result = repository().consume(
        approval_id=approval_id,
        requester_subject="requester",
        tool_name="calculator",
        arguments=arguments,
        session_id="session-1",
    )

    query, params = cursor.executions[0]

    assert "status = 'approved'" in query

    assert "requester_subject = %s" in query

    assert "tool_name = %s" in query

    assert "arguments_sha256 = %s" in query

    assert "IS NOT DISTINCT FROM %s" in query

    assert params == (
        approval_id,
        "requester",
        "calculator",
        fingerprint_tool_arguments(arguments),
        "session-1",
    )

    assert result.status is (ApprovalStatus.CONSUMED)


def test_consume_denies_on_binding_or_state_mismatch(
    monkeypatch,
):
    approval_id = str(uuid4())

    install_cursor(
        monkeypatch,
        None,
    )

    with pytest.raises(
        ApprovalConsumptionError,
        match="not consumable",
    ):
        repository().consume(
            approval_id=approval_id,
            requester_subject="wrong-user",
            tool_name="calculator",
            arguments={
                "a": 1,
                "b": 2,
            },
            session_id="session-1",
        )
