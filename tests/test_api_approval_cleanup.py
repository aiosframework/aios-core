from fastapi.testclient import TestClient

from src.api.dependencies import (
    authenticated_principal,
)
from src.api.main import (
    app,
    approval_repository,
)
from src.core.settings import settings
from src.security.base import Principal

OPERATOR = Principal(
    subject="approval-maintainer",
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


def test_operator_can_run_server_controlled_cleanup(
    monkeypatch,
):
    calls = []

    def purge_terminal(
        *,
        retention_seconds,
    ):
        calls.append(retention_seconds)
        return 7

    monkeypatch.setattr(
        approval_repository,
        "purge_terminal",
        purge_terminal,
    )

    previous = override_principal(OPERATOR)

    try:
        with TestClient(app) as client:
            response = client.post("/approvals/cleanup?retention_seconds=1")
    finally:
        restore_principal(previous)

    assert response.status_code == 200

    assert calls == [settings.APPROVAL_RETENTION_SECONDS]

    assert response.json() == {
        "deleted": 7,
        "retention_seconds": (settings.APPROVAL_RETENTION_SECONDS),
    }


def test_viewer_cannot_run_cleanup(
    monkeypatch,
):
    calls = []

    monkeypatch.setattr(
        approval_repository,
        "purge_terminal",
        lambda **kwargs: calls.append(kwargs),
    )

    previous = override_principal(VIEWER)

    try:
        with TestClient(app) as client:
            response = client.post("/approvals/cleanup")
    finally:
        restore_principal(previous)

    assert response.status_code == 403
    assert calls == []
