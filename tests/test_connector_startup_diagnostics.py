import logging

import pytest
from fastapi.testclient import (
    TestClient,
)

from src.api import main as api_main
from src.tools.runtime import (
    ToolRuntimeConfigurationError,
    build_tool_runtime,
    log_tool_runtime_configuration_error,
)


def base_runtime_kwargs():
    return {
        "filesystem_enabled": False,
        "filesystem_root": None,
        "filesystem_max_read_bytes": 65536,
        "https_enabled": False,
        "approval_repository_instance": None,
    }


def test_filesystem_missing_root_has_safe_diagnostic_code():
    with pytest.raises(
        ToolRuntimeConfigurationError,
    ) as error:
        build_tool_runtime(
            filesystem_enabled=True,
            filesystem_root=None,
            filesystem_max_read_bytes=65536,
            https_enabled=False,
            approval_repository_instance=None,
        )

    assert error.value.code == "filesystem_root_required"


def test_https_missing_target_has_safe_diagnostic_code():
    kwargs = base_runtime_kwargs()

    kwargs.update(
        {
            "https_enabled": True,
            "https_base_url": None,
            "https_allowed_hosts": ("api.example.com"),
        }
    )

    with pytest.raises(
        ToolRuntimeConfigurationError,
    ) as error:
        build_tool_runtime(**kwargs)

    assert error.value.code == "https_base_url_required"


def test_https_invalid_configuration_has_safe_diagnostic_code():
    kwargs = base_runtime_kwargs()

    kwargs.update(
        {
            "https_enabled": True,
            "https_base_url": ("http://api.example.com"),
            "https_allowed_hosts": ("api.example.com"),
        }
    )

    with pytest.raises(
        ToolRuntimeConfigurationError,
    ) as error:
        build_tool_runtime(**kwargs)

    assert error.value.code == "https_configuration_invalid"


def test_runtime_configuration_log_never_logs_error_message(
    caplog,
):
    secret = "synthetic-sensitive-value"

    error = ToolRuntimeConfigurationError("invalid configuration " + secret)

    with caplog.at_level(
        logging.ERROR,
        logger="src.tools.runtime",
    ):
        log_tool_runtime_configuration_error(error)

    assert secret not in caplog.text

    assert "Tool runtime configuration rejected." in caplog.text

    record = caplog.records[-1]

    assert record.diagnostic_code == ("tool_runtime_configuration_invalid")


def test_lifecycle_diagnostic_log_is_generic(
    caplog,
):
    secret = "synthetic-lifecycle-secret"

    with caplog.at_level(
        logging.ERROR,
        logger="src.api.main",
    ):
        api_main._log_connector_lifecycle_failure("startup")

    assert secret not in caplog.text

    assert "Connector lifecycle operation failed." in caplog.text

    record = caplog.records[-1]

    assert record.diagnostic_code == ("connector_lifecycle_startup_failed")


def test_health_and_readiness_have_distinct_semantics(
    tmp_path,
    monkeypatch,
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

    class NotStartedLifecycle:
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
        NotStartedLifecycle(),
    )

    monkeypatch.setattr(
        api_main,
        "tool_security_registrations",
        runtime.tool_security_registrations,
    )

    with TestClient(api_main.app) as client:
        health = client.get("/health")

        readiness = client.get("/ready")

    assert health.status_code == 200

    assert readiness.status_code == 503

    assert readiness.json() == {"detail": ("Service is not ready.")}

    body = readiness.text.lower()

    for forbidden in (
        str(root).lower(),
        "base_url",
        "allowed_hosts",
        "authorization",
        "bearer",
        "token",
    ):
        assert forbidden not in body
