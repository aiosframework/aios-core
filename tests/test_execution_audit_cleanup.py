from fastapi.testclient import (
    TestClient,
)

from src.api import main as api_main
from src.api.dependencies import (
    authenticated_principal,
)
from src.observability.execution_audit import (
    ExecutionAuditRepositoryError,
    ExecutionAuditValidationError,
)
from src.security.authorization import (
    Capability,
    principal_has_capability,
)
from src.security.base import (
    Principal,
)

OPERATOR = Principal(
    subject=("execution-maintenance-operator"),
    roles=frozenset(
        {
            "operator",
        }
    ),
)

VIEWER = Principal(
    subject=("execution-maintenance-viewer"),
    roles=frozenset(
        {
            "viewer",
        }
    ),
)


def override_principal(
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


def test_execution_maintenance_capability_is_dedicated():
    assert Capability.EXECUTION_MAINTAIN.value == "execution.maintain"

    assert Capability.EXECUTION_MAINTAIN is not Capability.APPROVAL_MAINTAIN

    assert principal_has_capability(
        OPERATOR,
        Capability.EXECUTION_MAINTAIN,
    )

    assert not principal_has_capability(
        VIEWER,
        Capability.EXECUTION_MAINTAIN,
    )


def test_operator_can_run_server_controlled_execution_cleanup(
    monkeypatch,
):
    calls = []

    monkeypatch.setattr(
        api_main.settings,
        "EXECUTION_AUDIT_RETENTION_DAYS",
        30,
    )

    def cleanup(
        *,
        retention_days,
    ):
        calls.append(retention_days)

        return 7

    monkeypatch.setattr(
        api_main.execution_audit_repository,
        "cleanup",
        cleanup,
    )

    previous = override_principal(OPERATOR)

    try:
        with TestClient(api_main.app) as client:
            response = client.post(
                "/executions/cleanup",
                params={
                    # Must be ignored:
                    # retention authority is
                    # server-side only.
                    "retention_days": 1,
                },
            )
    finally:
        restore_principal(previous)

    assert response.status_code == 200

    assert calls == [
        30,
    ]

    assert response.json() == {
        "deleted": 7,
        "retention_days": 30,
    }


def test_viewer_cannot_run_execution_cleanup(
    monkeypatch,
):
    calls = []

    def cleanup(
        **kwargs,
    ):
        calls.append(kwargs)

        return 0

    monkeypatch.setattr(
        api_main.execution_audit_repository,
        "cleanup",
        cleanup,
    )

    previous = override_principal(VIEWER)

    try:
        with TestClient(api_main.app) as client:
            response = client.post("/executions/cleanup")
    finally:
        restore_principal(previous)

    assert response.status_code == 403

    assert calls == []


def test_invalid_execution_retention_configuration_is_generic(
    monkeypatch,
):
    detail = "synthetic-retention-detail"

    def cleanup(
        **kwargs,
    ):
        raise (ExecutionAuditValidationError(detail))

    monkeypatch.setattr(
        api_main.execution_audit_repository,
        "cleanup",
        cleanup,
    )

    previous = override_principal(OPERATOR)

    try:
        with TestClient(api_main.app) as client:
            response = client.post("/executions/cleanup")
    finally:
        restore_principal(previous)

    assert response.status_code == 503

    assert response.json() == {"detail": ("Execution audit maintenance configuration is invalid.")}

    assert detail not in (response.text)


def test_execution_cleanup_repository_failure_is_generic(
    monkeypatch,
):
    detail = "synthetic-database-secret"

    def cleanup(
        **kwargs,
    ):
        raise (ExecutionAuditRepositoryError(detail))

    monkeypatch.setattr(
        api_main.execution_audit_repository,
        "cleanup",
        cleanup,
    )

    previous = override_principal(OPERATOR)

    try:
        with TestClient(api_main.app) as client:
            response = client.post("/executions/cleanup")
    finally:
        restore_principal(previous)

    assert response.status_code == 503

    assert response.json() == {"detail": ("Execution audit service is unavailable.")}

    assert detail not in (response.text)
