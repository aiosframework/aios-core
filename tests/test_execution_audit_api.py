from datetime import (
    UTC,
    datetime,
)
from uuid import uuid4

from fastapi.testclient import (
    TestClient,
)

from src.api import main as api_main
from src.api.dependencies import (
    authenticated_principal,
)
from src.observability.execution_audit import (
    ExecutionAuditRecord,
    ExecutionAuditRepositoryError,
    ExecutionAuditValidationError,
)
from src.security.base import (
    Principal,
)

OPERATOR = Principal(
    subject="execution-audit-operator",
    roles=frozenset(
        {
            "operator",
        }
    ),
)

VIEWER = Principal(
    subject="execution-audit-viewer",
    roles=frozenset(
        {
            "viewer",
        }
    ),
)


def record(
    *,
    execution_id=None,
):
    return ExecutionAuditRecord(
        execution_id=(execution_id or str(uuid4())),
        component="tool",
        component_name="calculator",
        outcome="succeeded",
        duration_ms=3.5,
        error_type=None,
        policy_decision="allow",
        policy_source="tool",
        created_at=datetime.now(UTC),
    )


def set_principal(
    principal,
):
    previous = api_main.app.dependency_overrides.get(authenticated_principal)

    api_main.app.dependency_overrides[authenticated_principal] = lambda: principal

    return previous


def restore_principal(
    previous,
):
    if previous is None:
        api_main.app.dependency_overrides.pop(
            authenticated_principal,
            None,
        )
    else:
        api_main.app.dependency_overrides[authenticated_principal] = previous


def test_operator_can_read_safe_execution_inventory(
    monkeypatch,
):
    item = record()
    calls = []

    class Repository:
        @staticmethod
        def list_recent(
            *,
            limit,
            execution_id,
        ):
            calls.append(
                (
                    limit,
                    execution_id,
                )
            )

            return [
                item,
            ]

    monkeypatch.setattr(
        api_main,
        "execution_audit_repository",
        Repository(),
    )

    previous = set_principal(OPERATOR)

    try:
        with TestClient(api_main.app) as client:
            response = client.get("/executions")
    finally:
        restore_principal(previous)

    assert response.status_code == 200

    assert calls == [
        (
            50,
            None,
        )
    ]

    body = response.json()

    assert len(body["executions"]) == 1

    event = body["executions"][0]

    assert set(event) == {
        "execution_id",
        "component",
        "component_name",
        "outcome",
        "duration_ms",
        "error_type",
        "policy_decision",
        "policy_source",
        "created_at",
    }

    assert event["execution_id"] == item.execution_id

    forbidden = {
        "prompt",
        "message",
        "response",
        "response_body",
        "arguments",
        "context",
        "principal",
        "approval_id",
        "session_id",
        "session_present",
        "authorization",
        "credentials",
        "token",
        "secret",
    }

    assert not (forbidden & set(event))


def test_execution_inventory_passes_read_only_uuid_filter(
    monkeypatch,
):
    execution_id = str(uuid4())

    calls = []

    class Repository:
        @staticmethod
        def list_recent(
            *,
            limit,
            execution_id,
        ):
            calls.append(
                (
                    limit,
                    execution_id,
                )
            )

            return []

    monkeypatch.setattr(
        api_main,
        "execution_audit_repository",
        Repository(),
    )

    previous = set_principal(OPERATOR)

    try:
        with TestClient(api_main.app) as client:
            response = client.get(
                "/executions",
                params={
                    "limit": 10,
                    "execution_id": (execution_id),
                },
            )
    finally:
        restore_principal(previous)

    assert response.status_code == 200

    assert calls == [
        (
            10,
            execution_id,
        )
    ]


def test_execution_inventory_rejects_invalid_query(
    monkeypatch,
):
    class Repository:
        @staticmethod
        def list_recent(
            **kwargs,
        ):
            raise (ExecutionAuditValidationError("synthetic detail"))

    monkeypatch.setattr(
        api_main,
        "execution_audit_repository",
        Repository(),
    )

    previous = set_principal(OPERATOR)

    try:
        with TestClient(api_main.app) as client:
            response = client.get(
                "/executions",
                params={
                    "execution_id": ("invalid"),
                },
            )
    finally:
        restore_principal(previous)

    assert response.status_code == 400

    assert response.json() == {"detail": ("Invalid execution audit query.")}

    assert "synthetic detail" not in response.text


def test_execution_inventory_repository_failure_is_generic(
    monkeypatch,
):
    secret = "synthetic-db-secret"

    class Repository:
        @staticmethod
        def list_recent(
            **kwargs,
        ):
            raise (ExecutionAuditRepositoryError(secret))

    monkeypatch.setattr(
        api_main,
        "execution_audit_repository",
        Repository(),
    )

    previous = set_principal(OPERATOR)

    try:
        with TestClient(api_main.app) as client:
            response = client.get("/executions")
    finally:
        restore_principal(previous)

    assert response.status_code == 503

    assert response.json() == {"detail": ("Execution audit service is unavailable.")}

    assert secret not in (response.text)


def test_viewer_cannot_read_execution_inventory(
    monkeypatch,
):
    calls = []

    class Repository:
        @staticmethod
        def list_recent(
            **kwargs,
        ):
            calls.append(kwargs)

            return []

    monkeypatch.setattr(
        api_main,
        "execution_audit_repository",
        Repository(),
    )

    previous = set_principal(VIEWER)

    try:
        with TestClient(api_main.app) as client:
            response = client.get("/executions")
    finally:
        restore_principal(previous)

    assert response.status_code == 403

    assert calls == []
