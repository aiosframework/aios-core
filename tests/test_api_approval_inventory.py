from datetime import (
    UTC,
    datetime,
    timedelta,
)

from fastapi.testclient import TestClient

from src.api.dependencies import (
    authenticated_principal,
)
from src.api.main import (
    app,
    approval_repository,
)
from src.approvals.base import (
    ApprovalAuditRecord,
    ApprovalAuditStatus,
)
from src.security.base import Principal

OPERATOR = Principal(
    subject="approval-auditor",
    roles=frozenset({"operator"}),
)

VIEWER = Principal(
    subject="approval-viewer",
    roles=frozenset({"viewer"}),
)


def override_principal(
    principal,
):
    previous = app.dependency_overrides.get(authenticated_principal)

    app.dependency_overrides[authenticated_principal] = lambda: principal

    return previous


def restore_principal(
    previous,
):
    if previous is None:
        app.dependency_overrides.pop(
            authenticated_principal,
            None,
        )
    else:
        app.dependency_overrides[authenticated_principal] = previous


def audit_record():
    now = datetime.now(UTC)

    return ApprovalAuditRecord(
        approval_id=("11111111-1111-1111-1111-111111111111"),
        requester_subject="requester",
        tool_name="calculator",
        session_id="session-1",
        status=(ApprovalAuditStatus.EXPIRED),
        decided_by_subject=None,
        created_at=now,
        expires_at=(now - timedelta(seconds=1)),
        decided_at=None,
        consumed_at=None,
    )


def test_operator_can_read_safe_approval_inventory(
    monkeypatch,
):
    calls = []

    def list_recent(
        *,
        limit,
    ):
        calls.append(limit)
        return [audit_record()]

    monkeypatch.setattr(
        approval_repository,
        "list_recent",
        list_recent,
    )

    previous = override_principal(OPERATOR)

    try:
        with TestClient(app) as client:
            response = client.get("/approvals?limit=25")
    finally:
        restore_principal(previous)

    assert response.status_code == 200
    assert calls == [25]

    item = response.json()["approvals"][0]

    assert item["status"] == "expired"

    for forbidden in (
        "arguments",
        "arguments_sha256",
        "prompt",
        "context",
    ):
        assert forbidden not in item


def test_viewer_cannot_read_approval_inventory(
    monkeypatch,
):
    calls = []

    monkeypatch.setattr(
        approval_repository,
        "list_recent",
        lambda **kwargs: calls.append(kwargs),
    )

    previous = override_principal(VIEWER)

    try:
        with TestClient(app) as client:
            response = client.get("/approvals")
    finally:
        restore_principal(previous)

    assert response.status_code == 403
    assert calls == []


def test_invalid_inventory_limit_is_rejected():
    previous = override_principal(OPERATOR)

    try:
        with TestClient(app) as client:
            response = client.get("/approvals?limit=201")
    finally:
        restore_principal(previous)

    assert response.status_code == 400
    assert response.json() == {"detail": ("Invalid approval query.")}
