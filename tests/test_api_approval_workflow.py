from datetime import UTC, datetime
from uuid import uuid4

from fastapi.testclient import TestClient

from src.api.dependencies import (
    authenticated_principal,
)
from src.api.main import (
    app,
    approval_repository,
    engine,
)
from src.approvals.base import (
    ApprovalRecord,
    ApprovalStatus,
)
from src.core.engine import (
    AIEngineApprovalRequiredError,
)
from src.security.base import Principal

OPERATOR = Principal(
    subject="approval-operator",
    roles=frozenset({"operator"}),
)

VIEWER = Principal(
    subject="approval-viewer",
    roles=frozenset({"viewer"}),
)


def approval_record(
    *,
    approval_id,
    status,
    decided_by_subject=None,
):
    now = datetime.now(UTC)

    return ApprovalRecord(
        approval_id=approval_id,
        requester_subject="requester",
        tool_name="calculator",
        arguments_sha256="0" * 64,
        session_id="session-1",
        status=status,
        decided_by_subject=(decided_by_subject),
        created_at=now,
        expires_at=now,
        decided_at=(None if status is ApprovalStatus.PENDING else now),
        consumed_at=None,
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


def test_operator_can_approve_and_reject(
    monkeypatch,
):
    approved_id = str(uuid4())
    rejected_id = str(uuid4())
    calls = []

    def approve(**kwargs):
        calls.append(
            (
                "approve",
                kwargs,
            )
        )

        return approval_record(
            approval_id=approved_id,
            status=ApprovalStatus.APPROVED,
            decided_by_subject=(kwargs["decided_by_subject"]),
        )

    def reject(**kwargs):
        calls.append(
            (
                "reject",
                kwargs,
            )
        )

        return approval_record(
            approval_id=rejected_id,
            status=ApprovalStatus.REJECTED,
            decided_by_subject=(kwargs["decided_by_subject"]),
        )

    monkeypatch.setattr(
        approval_repository,
        "approve",
        approve,
    )

    monkeypatch.setattr(
        approval_repository,
        "reject",
        reject,
    )

    previous = override_principal(OPERATOR)

    try:
        with TestClient(app) as client:
            approved = client.post(f"/approvals/{approved_id}/approve")

            rejected = client.post(f"/approvals/{rejected_id}/reject")
    finally:
        restore_principal(previous)

    assert approved.status_code == 200
    assert rejected.status_code == 200

    assert calls == [
        (
            "approve",
            {
                "approval_id": approved_id,
                "decided_by_subject": (OPERATOR.subject),
            },
        ),
        (
            "reject",
            {
                "approval_id": rejected_id,
                "decided_by_subject": (OPERATOR.subject),
            },
        ),
    ]


def test_viewer_cannot_decide_approval(
    monkeypatch,
):
    calls = []

    monkeypatch.setattr(
        approval_repository,
        "approve",
        lambda **kwargs: calls.append(kwargs),
    )

    previous = override_principal(VIEWER)

    try:
        with TestClient(app) as client:
            response = client.post(f"/approvals/{uuid4()}/approve")
    finally:
        restore_principal(previous)

    assert response.status_code == 403
    assert calls == []


def test_approval_id_is_returned_in_409(
    monkeypatch,
):
    approval_id = str(uuid4())

    def require_approval(
        *args,
        **kwargs,
    ):
        raise AIEngineApprovalRequiredError(
            "Tool execution requires approval.",
            approval_id=approval_id,
        )

    monkeypatch.setattr(
        engine,
        "run_agent",
        require_approval,
    )

    previous = override_principal(OPERATOR)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/agents/assistant/run",
                json={
                    "message": "calculate",
                },
            )
    finally:
        restore_principal(previous)

    assert response.status_code == 409

    assert response.json() == {
        "detail": {
            "message": ("Tool execution requires approval."),
            "approval_id": approval_id,
        }
    }


def test_retry_approval_id_reaches_engine(
    monkeypatch,
):
    approval_id = str(uuid4())
    captured = {}

    def run_agent(
        *args,
        **kwargs,
    ):
        captured.update(kwargs)

        return {
            "response": "ok",
            "metadata": {},
        }

    monkeypatch.setattr(
        engine,
        "run_agent",
        run_agent,
    )

    previous = override_principal(OPERATOR)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/agents/assistant/run",
                json={
                    "message": "calculate",
                    "approval_id": (approval_id),
                },
            )
    finally:
        restore_principal(previous)

    assert response.status_code == 200

    assert captured["approval_id"] == approval_id
