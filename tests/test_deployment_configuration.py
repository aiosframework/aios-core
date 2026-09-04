from types import SimpleNamespace

import pytest
from fastapi.testclient import (
    TestClient,
)
from pydantic import SecretStr

from src.api import main as api_main
from src.core.deployment import (
    DeploymentConfigurationError,
    validate_deployment_configuration,
)


def config(
    *,
    mode="development",
    postgres_password="change_this_password",
    api_token=None,
    litellm_master_key="synthetic-master-key",
):
    return SimpleNamespace(
        DEPLOYMENT_MODE=mode,
        POSTGRES_PASSWORD=(postgres_password),
        API_AUTH_TOKEN=api_token,
        LITELLM_MASTER_KEY=(litellm_master_key),
    )


def test_development_preserves_local_defaults():
    assert validate_deployment_configuration(config()) == "development"


def test_production_rejects_placeholder_postgres_password():
    with pytest.raises(
        DeploymentConfigurationError,
    ) as exc_info:
        validate_deployment_configuration(
            config(
                mode="production",
                api_token=SecretStr("synthetic-api-token"),
            )
        )

    assert str(exc_info.value) == "Production configuration is invalid."

    assert "change_this_password" not in str(exc_info.value)


def test_production_rejects_missing_api_token():
    with pytest.raises(
        DeploymentConfigurationError,
    ) as exc_info:
        validate_deployment_configuration(
            config(
                mode="production",
                postgres_password=("synthetic-db-password"),
            )
        )

    assert str(exc_info.value) == "Production configuration is invalid."


def test_production_rejects_empty_litellm_key():
    with pytest.raises(
        DeploymentConfigurationError,
    ) as exc_info:
        validate_deployment_configuration(
            config(
                mode="production",
                postgres_password=("synthetic-db-password"),
                api_token=SecretStr("synthetic-api-token"),
                litellm_master_key="",
            )
        )

    assert str(exc_info.value) == "Production configuration is invalid."


def test_valid_production_configuration_is_accepted():
    assert (
        validate_deployment_configuration(
            config(
                mode="production",
                postgres_password=("synthetic-db-password"),
                api_token=SecretStr("synthetic-api-token"),
            )
        )
        == "production"
    )


def test_invalid_deployment_mode_fails_closed():
    with pytest.raises(
        DeploymentConfigurationError,
    ) as exc_info:
        validate_deployment_configuration(
            config(
                mode="unexpected",
            )
        )

    assert str(exc_info.value) == "Deployment configuration is invalid."


def test_lifespan_validates_before_connector_start(
    monkeypatch,
):
    calls = []

    def reject_configuration():
        calls.append("validate")

        raise DeploymentConfigurationError("Production configuration is invalid.")

    def start_connector():
        calls.append("connector")

    monkeypatch.setattr(
        api_main,
        "validate_deployment_configuration",
        reject_configuration,
    )

    monkeypatch.setattr(
        api_main.connector_lifecycle,
        "start",
        start_connector,
    )

    with (
        pytest.raises(
            DeploymentConfigurationError,
        ),
        TestClient(api_main.app),
    ):
        pass

    assert calls == [
        "validate",
    ]
