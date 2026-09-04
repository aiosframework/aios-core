import inspect

import pytest
from fastapi.testclient import TestClient

from src.api import main as api_main
from src.approvals.base import (
    ApprovalRepositoryError,
    ApprovalValidationError,
)
from src.core.settings import settings
from src.observability.execution_audit import (
    ExecutionAuditRepositoryError,
    ExecutionAuditValidationError,
)
from src.security.base import Principal

OPERATOR = Principal(
    subject="maintenance-status-operator",
    roles=frozenset({"operator"}),
)


def test_invalid_maintenance_retention_is_rejected():
    with pytest.raises(
        ApprovalValidationError,
    ):
        (api_main.approval_repository.count_purge_eligible(retention_seconds=0))

    with pytest.raises(
        ExecutionAuditValidationError,
    ):
        (api_main.execution_audit_repository.count_cleanup_eligible(retention_days=0))


def test_approval_count_query_is_read_only():
    source = inspect.getsource(type(api_main.approval_repository).count_purge_eligible).lower()

    assert "select" in source
    assert "count(*)" in source

    for forbidden in (
        "delete from",
        "returning",
        "approval_id",
        "requester_subject",
        "decided_by_subject",
        "session_id",
        "arguments",
    ):
        assert forbidden not in source


def test_execution_count_query_is_read_only():
    source = inspect.getsource(
        type(api_main.execution_audit_repository).count_cleanup_eligible
    ).lower()

    assert "select" in source
    assert "count(*)" in source

    for forbidden in (
        "delete from",
        "returning",
        "execution_id",
        "component_name",
        "error_type",
        "policy_decision",
        "policy_source",
    ):
        assert forbidden not in source


def test_maintenance_status_route_uses_inventory_read_boundary():
    route = next(
        route
        for route in api_main.app.routes
        if getattr(
            route,
            "path",
            None,
        )
        == "/maintenance/status"
    )

    assert "GET" in route.methods

    dependency_calls = {dependency.call for dependency in route.dependant.dependencies}

    assert api_main.inventory_principal in dependency_calls


def test_maintenance_status_returns_safe_server_controlled_counts(
    monkeypatch,
):
    monkeypatch.setattr(
        api_main.approval_repository,
        "count_purge_eligible",
        lambda *, retention_seconds: 7,
    )

    monkeypatch.setattr(
        api_main.execution_audit_repository,
        "count_cleanup_eligible",
        lambda *, retention_days: 11,
    )

    api_main.app.dependency_overrides[api_main.inventory_principal] = lambda: OPERATOR

    try:
        with TestClient(api_main.app) as client:
            response = client.get("/maintenance/status")
    finally:
        api_main.app.dependency_overrides.pop(
            api_main.inventory_principal,
            None,
        )

    assert response.status_code == 200

    assert response.json() == {
        "approval_retention_seconds": (settings.APPROVAL_RETENTION_SECONDS),
        "approval_eligible_count": 7,
        "execution_retention_days": (settings.EXECUTION_AUDIT_RETENTION_DAYS),
        "execution_eligible_count": 11,
    }

    body = response.text.lower()

    for forbidden in (
        "approval_id",
        "execution_id",
        "requester_subject",
        "decided_by_subject",
        "session_id",
        "prompt",
        "arguments",
        "authorization",
        "bearer",
        "credential",
        "token",
        "secret",
    ):
        assert forbidden not in body


def test_client_retention_override_has_no_authority(
    monkeypatch,
):
    observed = {}

    def approval_count(
        *,
        retention_seconds,
    ):
        observed["approval"] = retention_seconds
        return 3

    def execution_count(
        *,
        retention_days,
    ):
        observed["execution"] = retention_days
        return 4

    monkeypatch.setattr(
        api_main.approval_repository,
        "count_purge_eligible",
        approval_count,
    )

    monkeypatch.setattr(
        api_main.execution_audit_repository,
        "count_cleanup_eligible",
        execution_count,
    )

    api_main.app.dependency_overrides[api_main.inventory_principal] = lambda: OPERATOR

    try:
        with TestClient(api_main.app) as client:
            response = client.get(
                "/maintenance/status?approval_retention_seconds=1&execution_retention_days=1"
            )
    finally:
        api_main.app.dependency_overrides.pop(
            api_main.inventory_principal,
            None,
        )

    assert response.status_code == 200

    assert observed == {
        "approval": (settings.APPROVAL_RETENTION_SECONDS),
        "execution": (settings.EXECUTION_AUDIT_RETENTION_DAYS),
    }


def test_approval_repository_failure_is_generic(
    monkeypatch,
):
    def fail(
        *,
        retention_seconds,
    ):
        raise ApprovalRepositoryError("synthetic repository detail")

    monkeypatch.setattr(
        api_main.approval_repository,
        "count_purge_eligible",
        fail,
    )

    api_main.app.dependency_overrides[api_main.inventory_principal] = lambda: OPERATOR

    try:
        with TestClient(api_main.app) as client:
            response = client.get("/maintenance/status")
    finally:
        api_main.app.dependency_overrides.pop(
            api_main.inventory_principal,
            None,
        )

    assert response.status_code == 503

    assert response.json() == {"detail": ("Maintenance status is unavailable.")}

    assert "synthetic repository detail" not in response.text


def test_execution_repository_failure_is_generic(
    monkeypatch,
):
    monkeypatch.setattr(
        api_main.approval_repository,
        "count_purge_eligible",
        lambda *, retention_seconds: 0,
    )

    def fail(
        *,
        retention_days,
    ):
        raise ExecutionAuditRepositoryError("synthetic execution detail")

    monkeypatch.setattr(
        api_main.execution_audit_repository,
        "count_cleanup_eligible",
        fail,
    )

    api_main.app.dependency_overrides[api_main.inventory_principal] = lambda: OPERATOR

    try:
        with TestClient(api_main.app) as client:
            response = client.get("/maintenance/status")
    finally:
        api_main.app.dependency_overrides.pop(
            api_main.inventory_principal,
            None,
        )

    assert response.status_code == 503

    assert response.json() == {"detail": ("Maintenance status is unavailable.")}

    assert "synthetic execution detail" not in response.text


def test_validation_failure_is_generic(
    monkeypatch,
):
    def fail(
        *,
        retention_seconds,
    ):
        raise ApprovalValidationError("synthetic validation detail")

    monkeypatch.setattr(
        api_main.approval_repository,
        "count_purge_eligible",
        fail,
    )

    api_main.app.dependency_overrides[api_main.inventory_principal] = lambda: OPERATOR

    try:
        with TestClient(api_main.app) as client:
            response = client.get("/maintenance/status")
    finally:
        api_main.app.dependency_overrides.pop(
            api_main.inventory_principal,
            None,
        )

    assert response.status_code == 503

    assert response.json() == {"detail": ("Maintenance status is unavailable.")}

    assert "synthetic validation detail" not in response.text
