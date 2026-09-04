from dataclasses import dataclass

from pydantic import ValidationError

from src.connectors.filesystem import (
    FilesystemConnectorConfigurationError,
    LocalFilesystemConnector,
    build_local_filesystem_tool_registration,
)
from src.connectors.https_api import (
    HttpsApiConnector,
    HttpsApiConnectorConfigurationError,
    build_https_api_tool_registration,
)
from src.connectors.registry import (
    ConnectorRegistry,
    ConnectorRegistryError,
)
from src.security.authorization import (
    Capability,
)
from src.tools.base import (
    ToolRiskLevel,
)
from src.tools.calculator import (
    CalculatorTool,
)
from src.tools.policy import (
    ToolPolicyDecision,
)
from src.tools.security_contract import (
    ToolSecurityContractError,
    ToolSecurityRegistration,
    build_tool_security_contract,
)


@dataclass(frozen=True)
class ConnectorPreflightConfig:
    filesystem_enabled: bool = False
    filesystem_root: str | None = None
    filesystem_max_read_bytes: int = 65536

    https_enabled: bool = False
    https_name: str = "external-api"
    https_description: str = "Configured external HTTPS API."
    https_base_url: str | None = None
    https_allowed_hosts: tuple[
        str,
        ...,
    ] = ()
    https_timeout_seconds: float = 5.0
    https_max_response_bytes: int = 1048576
    https_bearer_token: str | None = None


@dataclass(frozen=True)
class ConnectorPreflightResult:
    ok: bool
    diagnostic_code: str


def _failure(
    code: str,
) -> ConnectorPreflightResult:
    return ConnectorPreflightResult(
        ok=False,
        diagnostic_code=code,
    )


def validate_connector_preflight(
    config: ConnectorPreflightConfig,
) -> ConnectorPreflightResult:
    if not isinstance(
        config.filesystem_enabled,
        bool,
    ):
        return _failure("filesystem_enabled_invalid")

    if not isinstance(
        config.https_enabled,
        bool,
    ):
        return _failure("https_enabled_invalid")

    registry = ConnectorRegistry()

    registrations: list[ToolSecurityRegistration] = [
        ToolSecurityRegistration(
            tool=CalculatorTool(),
            required_capability=(Capability.TOOL_COMPUTE),
            decision=(ToolPolicyDecision.ALLOW),
        )
    ]

    if config.filesystem_enabled:
        if (
            not isinstance(
                config.filesystem_root,
                str,
            )
            or not config.filesystem_root.strip()
        ):
            return _failure("filesystem_root_required")

        try:
            filesystem = LocalFilesystemConnector(
                config.filesystem_root.strip(),
                max_read_bytes=(config.filesystem_max_read_bytes),
            )
        except FilesystemConnectorConfigurationError:
            return _failure("filesystem_configuration_invalid")

        try:
            registry.register(filesystem)
        except ConnectorRegistryError:
            return _failure("connector_registry_invalid")

        registrations.append(build_local_filesystem_tool_registration(filesystem))

    if config.https_enabled:
        if (
            not isinstance(
                config.https_base_url,
                str,
            )
            or not config.https_base_url.strip()
        ):
            return _failure("https_base_url_required")

        if (
            not isinstance(
                config.https_allowed_hosts,
                tuple,
            )
            or not config.https_allowed_hosts
        ):
            return _failure("https_allowlist_required")

        if config.https_bearer_token is not None and not isinstance(
            config.https_bearer_token,
            str,
        ):
            return _failure("https_bearer_token_invalid")

        server_headers: dict[
            str,
            str,
        ] = {}

        if config.https_bearer_token is not None and config.https_bearer_token.strip():
            server_headers["Authorization"] = "Bearer " + config.https_bearer_token

        try:
            https = HttpsApiConnector(
                name=config.https_name,
                description=(config.https_description),
                base_url=(config.https_base_url.strip()),
                allowed_hosts=(config.https_allowed_hosts),
                server_headers=(server_headers),
                timeout_seconds=(config.https_timeout_seconds),
                max_response_bytes=(config.https_max_response_bytes),
            )
        except HttpsApiConnectorConfigurationError:
            return _failure("https_configuration_invalid")

        try:
            registry.register(https)
        except ConnectorRegistryError:
            return _failure("connector_registry_invalid")

        registrations.append(build_https_api_tool_registration(https))

    try:
        contract = build_tool_security_contract(
            registrations,
            minimum_approval_risk=(ToolRiskLevel.MEDIUM),
        )
    except ToolSecurityContractError:
        return _failure("tool_security_contract_invalid")

    connector_names = set(registry.names())

    mapped_connectors = {
        registration.tool.connector_name.strip().lower()
        for registration in (
            contract.registry.registrations()
            if hasattr(
                contract.registry,
                "registrations",
            )
            else ()
        )
        if hasattr(
            registration.tool,
            "connector_name",
        )
    }

    if mapped_connectors and mapped_connectors != connector_names:
        return _failure("connector_mapping_invalid")

    return ConnectorPreflightResult(
        ok=True,
        diagnostic_code=("connector_preflight_ok"),
    )


def _settings_config() -> ConnectorPreflightConfig:
    from src.core.settings import (
        settings,
    )

    allowed_hosts = tuple(
        host.strip() for host in (settings.HTTPS_CONNECTOR_ALLOWED_HOSTS.split(",")) if host.strip()
    )

    bearer_token = (
        settings.HTTPS_CONNECTOR_BEARER_TOKEN.get_secret_value()
        if settings.HTTPS_CONNECTOR_BEARER_TOKEN is not None
        else None
    )

    return ConnectorPreflightConfig(
        filesystem_enabled=(settings.FILESYSTEM_CONNECTOR_ENABLED),
        filesystem_root=(settings.FILESYSTEM_CONNECTOR_ROOT),
        filesystem_max_read_bytes=(settings.FILESYSTEM_MAX_READ_BYTES),
        https_enabled=(settings.HTTPS_CONNECTOR_ENABLED),
        https_name=(settings.HTTPS_CONNECTOR_NAME),
        https_description=(settings.HTTPS_CONNECTOR_DESCRIPTION),
        https_base_url=(settings.HTTPS_CONNECTOR_BASE_URL),
        https_allowed_hosts=(allowed_hosts),
        https_timeout_seconds=(settings.HTTPS_CONNECTOR_TIMEOUT_SECONDS),
        https_max_response_bytes=(settings.HTTPS_CONNECTOR_MAX_RESPONSE_BYTES),
        https_bearer_token=(bearer_token),
    )


def main() -> int:
    try:
        config = _settings_config()
    except ValidationError:
        print("settings_validation_failed")

        return 2

    result = validate_connector_preflight(config)

    print(result.diagnostic_code)

    if result.ok:
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
