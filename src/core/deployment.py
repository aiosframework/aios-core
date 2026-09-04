from pydantic import SecretStr

from src.core.settings import (
    Settings,
    settings,
)


class DeploymentConfigurationError(RuntimeError):
    pass


_ALLOWED_MODES = frozenset(
    {
        "development",
        "production",
    }
)

_INSECURE_POSTGRES_PASSWORDS = frozenset(
    {
        "",
        "change_this_password",
    }
)


def _deployment_mode(
    config: Settings,
) -> str:
    value = config.DEPLOYMENT_MODE

    if not isinstance(
        value,
        str,
    ):
        raise DeploymentConfigurationError("Deployment configuration is invalid.")

    normalized = value.strip().lower()

    if normalized not in _ALLOWED_MODES:
        raise DeploymentConfigurationError("Deployment configuration is invalid.")

    return normalized


def _secret_is_configured(
    value: SecretStr | None,
) -> bool:
    if value is None:
        return False

    secret = value.get_secret_value()

    return bool(secret.strip())


def validate_deployment_configuration(
    config: Settings | None = None,
) -> str:
    active = settings if config is None else config

    mode = _deployment_mode(active)

    if mode == "development":
        return mode

    postgres_password = active.POSTGRES_PASSWORD

    if (
        not isinstance(
            postgres_password,
            str,
        )
        or postgres_password.strip() in _INSECURE_POSTGRES_PASSWORDS
    ):
        raise DeploymentConfigurationError("Production configuration is invalid.")

    if not _secret_is_configured(active.API_AUTH_TOKEN):
        raise DeploymentConfigurationError("Production configuration is invalid.")

    master_key = active.LITELLM_MASTER_KEY

    if (
        not isinstance(
            master_key,
            str,
        )
        or not master_key.strip()
    ):
        raise DeploymentConfigurationError("Production configuration is invalid.")

    return mode
