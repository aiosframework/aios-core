from dataclasses import asdict

import pytest
from fastapi.testclient import (
    TestClient,
)

import src.connectors.operations as connector_operations_module
from src.api import main as api_main
from src.connectors.operations import (
    ConnectorOperationsError,
    build_connector_inventory,
    connector_readiness,
)
from src.core.engine import DependencyReadiness
from src.security.base import Principal
from src.tools.runtime import (
    build_tool_runtime,
)


@pytest.fixture(autouse=True)
def dependency_readiness_ready(
    monkeypatch,
):
    monkeypatch.setattr(
        api_main.engine,
        "dependency_readiness",
        lambda: DependencyReadiness(
            postgres=True,
            redis=True,
            qdrant=True,
            litellm=True,
        ),
    )


OPERATOR = Principal(
    subject="connector-ops-operator",
    roles=frozenset({"operator"}),
)


def filesystem_runtime(
    tmp_path,
):
    root = tmp_path / "sandbox"

    root.mkdir()

    runtime = build_tool_runtime(
        filesystem_enabled=True,
        filesystem_root=str(root),
        filesystem_max_read_bytes=65536,
        https_enabled=False,
        approval_repository_instance=None,
    )

    return runtime, root


def test_connector_inventory_is_safe_and_mapped(
    tmp_path,
):
    runtime, root = filesystem_runtime(tmp_path)

    records = build_connector_inventory(
        runtime.connector_registry,
        runtime.connector_lifecycle,
        runtime.tool_security_registrations,
    )

    assert len(records) == 1

    record = records[0]

    assert asdict(record) == {
        "name": "local-filesystem",
        "lifecycle": "not_started",
        "tool_name": "filesystem",
        "category": "filesystem",
        "risk": "high",
    }

    serialized = repr(asdict(record))

    assert str(root) not in serialized

    for forbidden in (
        "base_url",
        "allowed_hosts",
        "authorization",
        "bearer",
        "token",
    ):
        assert forbidden not in serialized.lower()


def test_inventory_reflects_lifecycle(
    tmp_path,
):
    runtime, _ = filesystem_runtime(tmp_path)

    runtime.connector_lifecycle.start()

    try:
        records = build_connector_inventory(
            runtime.connector_registry,
            runtime.connector_lifecycle,
            runtime.tool_security_registrations,
        )

        assert records[0].lifecycle == "started"
    finally:
        runtime.connector_lifecycle.close()


def test_inventory_fails_closed_on_missing_mapping(
    tmp_path,
):
    runtime, _ = filesystem_runtime(tmp_path)

    with pytest.raises(
        ConnectorOperationsError,
        match="mapping",
    ):
        build_connector_inventory(
            runtime.connector_registry,
            runtime.connector_lifecycle,
            (),
        )


def test_readiness_is_ready_with_no_connectors():
    runtime = build_tool_runtime(
        filesystem_enabled=False,
        filesystem_root=None,
        filesystem_max_read_bytes=65536,
        https_enabled=False,
        approval_repository_instance=None,
    )

    state = connector_readiness(
        runtime.connector_registry,
        runtime.connector_lifecycle,
        runtime.tool_security_registrations,
    )

    assert state.ready is True
    assert state.registered == 0
    assert state.started == 0


def test_readiness_fails_closed_before_connector_start(
    tmp_path,
):
    runtime, _ = filesystem_runtime(tmp_path)

    state = connector_readiness(
        runtime.connector_registry,
        runtime.connector_lifecycle,
        runtime.tool_security_registrations,
    )

    assert state.ready is False
    assert state.registered == 1
    assert state.started == 0


def test_readiness_becomes_ready_after_start(
    tmp_path,
):
    runtime, _ = filesystem_runtime(tmp_path)

    runtime.connector_lifecycle.start()

    try:
        state = connector_readiness(
            runtime.connector_registry,
            runtime.connector_lifecycle,
            runtime.tool_security_registrations,
        )

        assert state.ready is True
        assert state.registered == 1
        assert state.started == 1
    finally:
        runtime.connector_lifecycle.close()


def test_connector_inventory_api_is_protected_and_safe(
    tmp_path,
    monkeypatch,
):
    runtime, root = filesystem_runtime(tmp_path)

    monkeypatch.setattr(
        api_main,
        "connector_registry",
        runtime.connector_registry,
    )

    monkeypatch.setattr(
        api_main,
        "connector_lifecycle",
        runtime.connector_lifecycle,
    )

    monkeypatch.setattr(
        api_main,
        "tool_security_registrations",
        runtime.tool_security_registrations,
    )

    api_main.app.dependency_overrides[api_main.inventory_principal] = lambda: OPERATOR

    try:
        with TestClient(api_main.app) as client:
            response = client.get("/connectors")

            assert response.status_code == 200

            assert response.json() == {
                "connectors": [
                    {
                        "name": ("local-filesystem"),
                        "lifecycle": ("started"),
                        "tool_name": ("filesystem"),
                        "category": ("filesystem"),
                        "risk": "high",
                    }
                ]
            }

            body = response.text.lower()

            assert str(root).lower() not in body

            for forbidden in (
                "base_url",
                "allowed_hosts",
                "authorization",
                "bearer",
                "token",
            ):
                assert forbidden not in body

            ready = client.get("/ready")

            assert ready.status_code == 200

            assert ready.json() == {
                "status": "ready",
                "connectors_registered": 1,
                "connectors_started": 1,
            }
    finally:
        api_main.app.dependency_overrides.pop(
            api_main.inventory_principal,
            None,
        )

    assert runtime.connector_lifecycle.started_names() == []


def test_public_readiness_returns_503_on_lifecycle_drift(
    tmp_path,
    monkeypatch,
):
    runtime, _ = filesystem_runtime(tmp_path)

    class InconsistentLifecycle:
        @staticmethod
        def start():
            return None

        @staticmethod
        def close():
            return None

        @staticmethod
        def started_names():
            return []

    monkeypatch.setattr(
        api_main,
        "connector_registry",
        runtime.connector_registry,
    )

    monkeypatch.setattr(
        api_main,
        "connector_lifecycle",
        InconsistentLifecycle(),
    )

    monkeypatch.setattr(
        api_main,
        "tool_security_registrations",
        runtime.tool_security_registrations,
    )

    with TestClient(api_main.app) as client:
        response = client.get("/ready")

        assert response.status_code == 503

        assert response.json() == {"detail": ("Service is not ready.")}

        body = response.text.lower()

        for forbidden in (
            "local-filesystem",
            "filesystem",
            "root",
            "base_url",
            "allowed_hosts",
            "authorization",
            "bearer",
            "token",
        ):
            assert forbidden not in body


def test_readiness_fails_closed_on_malformed_mapping_with_no_connectors(
    monkeypatch,
):
    runtime = build_tool_runtime(
        filesystem_enabled=False,
        filesystem_root=None,
        filesystem_max_read_bytes=65536,
        https_enabled=False,
        approval_repository_instance=None,
    )

    def malformed_mapping(
        registrations,
    ):
        raise ConnectorOperationsError("synthetic malformed mapping")

    monkeypatch.setattr(
        connector_operations_module,
        "_connector_registrations",
        malformed_mapping,
    )

    state = connector_readiness(
        runtime.connector_registry,
        runtime.connector_lifecycle,
        runtime.tool_security_registrations,
    )

    assert state.ready is False
    assert state.registered == 0
    assert state.started == 0
