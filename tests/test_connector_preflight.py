import socket

import src.connectors.https_api as https_module
import src.connectors.preflight as preflight_module
from src.connectors.filesystem import (
    LocalFilesystemConnector,
)
from src.connectors.https_api import (
    HttpsApiConnector,
)
from src.connectors.preflight import (
    ConnectorPreflightConfig,
    validate_connector_preflight,
)


def test_default_disabled_preflight_is_ok():
    result = validate_connector_preflight(ConnectorPreflightConfig())

    assert result.ok is True

    assert result.diagnostic_code == "connector_preflight_ok"


def test_filesystem_enabled_requires_root():
    result = validate_connector_preflight(
        ConnectorPreflightConfig(
            filesystem_enabled=True,
        )
    )

    assert result.ok is False

    assert result.diagnostic_code == "filesystem_root_required"


def test_invalid_filesystem_root_fails_closed(
    tmp_path,
):
    result = validate_connector_preflight(
        ConnectorPreflightConfig(
            filesystem_enabled=True,
            filesystem_root=str(tmp_path / "missing"),
        )
    )

    assert result.ok is False

    assert result.diagnostic_code == ("filesystem_configuration_invalid")


def test_https_enabled_requires_base_url():
    result = validate_connector_preflight(
        ConnectorPreflightConfig(
            https_enabled=True,
            https_allowed_hosts=("api.example.com",),
        )
    )

    assert result.ok is False

    assert result.diagnostic_code == "https_base_url_required"


def test_https_enabled_requires_allowlist():
    result = validate_connector_preflight(
        ConnectorPreflightConfig(
            https_enabled=True,
            https_base_url=("https://api.example.com"),
        )
    )

    assert result.ok is False

    assert result.diagnostic_code == "https_allowlist_required"


def test_invalid_https_configuration_fails_closed():
    result = validate_connector_preflight(
        ConnectorPreflightConfig(
            https_enabled=True,
            https_base_url=("http://api.example.com"),
            https_allowed_hosts=("api.example.com",),
        )
    )

    assert result.ok is False

    assert result.diagnostic_code == ("https_configuration_invalid")


def test_preflight_does_not_start_or_use_network(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "sandbox"

    root.mkdir()

    def unexpected_call(
        *args,
        **kwargs,
    ):
        raise AssertionError("preflight performed runtime side effect")

    monkeypatch.setattr(
        LocalFilesystemConnector,
        "start",
        unexpected_call,
    )

    monkeypatch.setattr(
        HttpsApiConnector,
        "start",
        unexpected_call,
    )

    monkeypatch.setattr(
        https_module.socket,
        "getaddrinfo",
        unexpected_call,
    )

    monkeypatch.setattr(
        socket,
        "create_connection",
        unexpected_call,
    )

    result = validate_connector_preflight(
        ConnectorPreflightConfig(
            filesystem_enabled=True,
            filesystem_root=(str(root)),
            https_enabled=True,
            https_name=("synthetic-api"),
            https_description=("Synthetic API."),
            https_base_url=("https://api.example.com/v1"),
            https_allowed_hosts=("api.example.com",),
            https_bearer_token=("synthetic-secret"),
        )
    )

    assert result.ok is True

    assert result.diagnostic_code == "connector_preflight_ok"


def test_cli_prints_only_safe_success_code(
    monkeypatch,
    capsys,
):
    secret = "synthetic-cli-secret"

    monkeypatch.setattr(
        preflight_module,
        "_settings_config",
        lambda: ConnectorPreflightConfig(
            https_enabled=True,
            https_name="safe-api",
            https_description=("Safe API."),
            https_base_url=("https://api.example.com"),
            https_allowed_hosts=("api.example.com",),
            https_bearer_token=(secret),
        ),
    )

    status = preflight_module.main()

    captured = capsys.readouterr()

    assert status == 0

    assert captured.out == "connector_preflight_ok\n"

    assert captured.err == ""

    assert secret not in captured.out

    assert secret not in captured.err


def test_cli_invalid_configuration_is_safe_nonzero(
    monkeypatch,
    capsys,
):
    secret = "synthetic-invalid-secret"

    monkeypatch.setattr(
        preflight_module,
        "_settings_config",
        lambda: ConnectorPreflightConfig(
            https_enabled=True,
            https_name="bad-api",
            https_description=("Bad API."),
            https_base_url=("http://api.example.com"),
            https_allowed_hosts=("api.example.com",),
            https_bearer_token=(secret),
        ),
    )

    status = preflight_module.main()

    captured = capsys.readouterr()

    assert status == 2

    assert captured.out == ("https_configuration_invalid\n")

    assert captured.err == ""

    assert secret not in captured.out

    assert secret not in captured.err


def test_tool_name_collision_fails_closed():
    result = validate_connector_preflight(
        ConnectorPreflightConfig(
            https_enabled=True,
            https_name="calculator",
            https_description=("Collision."),
            https_base_url=("https://api.example.com"),
            https_allowed_hosts=("api.example.com",),
        )
    )

    assert result.ok is False

    assert result.diagnostic_code == ("tool_security_contract_invalid")


def test_connector_name_collision_fails_closed(
    tmp_path,
):
    root = tmp_path / "sandbox"

    root.mkdir()

    result = validate_connector_preflight(
        ConnectorPreflightConfig(
            filesystem_enabled=True,
            filesystem_root=(str(root)),
            https_enabled=True,
            https_name=("local-filesystem"),
            https_description=("Collision."),
            https_base_url=("https://api.example.com"),
            https_allowed_hosts=("api.example.com",),
        )
    )

    assert result.ok is False

    assert result.diagnostic_code == ("connector_registry_invalid")
