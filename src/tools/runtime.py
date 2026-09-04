import logging
from dataclasses import dataclass

from src.approvals.postgres_repository import (
    PostgresApprovalRepository,
)
from src.approvals.runtime import (
    approval_repository,
)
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
from src.connectors.lifecycle import (
    ConnectorLifecycleManager,
)
from src.connectors.registry import (
    ConnectorRegistry,
)
from src.core.settings import settings
from src.observability.execution_audit import (
    CompositeToolExecutionObserver,
    PostgresExecutionAuditRepository,
    PostgresToolExecutionObserver,
)
from src.observability.runtime import execution_audit_repository
from src.security.authorization import (
    Capability,
)
from src.tools.base import (
    ToolRiskLevel,
)
from src.tools.calculator import (
    CalculatorTool,
)
from src.tools.observability import (
    LoggingToolExecutionObserver,
    ToolExecutionObserver,
)
from src.tools.policy import (
    ToolPolicyDecision,
)
from src.tools.security_contract import (
    ToolSecurityContract,
    ToolSecurityRegistration,
    build_tool_security_contract,
)
from src.tools.service import ToolService

_runtime_logger = logging.getLogger(__name__)


def _runtime_configuration_code(
    message: str,
) -> str:
    if message.startswith("filesystem_enabled must"):
        return "filesystem_enabled_invalid"

    if message.startswith("https_enabled must"):
        return "https_enabled_invalid"

    if "filesystem connector root is required" in message:
        return "filesystem_root_required"

    if "filesystem connector configuration is invalid" in message:
        return "filesystem_configuration_invalid"

    if "HTTPS connector base URL is required" in message:
        return "https_base_url_required"

    if "HTTPS connector allowlist is required" in message:
        return "https_allowlist_required"

    if "HTTPS bearer token must be a string" in message:
        return "https_bearer_token_invalid"

    if "HTTPS connector configuration is invalid" in message:
        return "https_configuration_invalid"

    return "tool_runtime_configuration_invalid"


class ToolRuntimeConfigurationError(RuntimeError):
    def __init__(
        self,
        message: str,
    ):
        super().__init__(message)

        self.code = _runtime_configuration_code(message)


def log_tool_runtime_configuration_error(
    error: ToolRuntimeConfigurationError,
) -> None:
    _runtime_logger.error(
        "Tool runtime configuration rejected.",
        extra={
            "diagnostic_code": (error.code),
        },
    )


@dataclass(frozen=True)
class ToolRuntimeComponents:
    tool_security_registrations: tuple[
        ToolSecurityRegistration,
        ...,
    ]
    tool_security_contract: ToolSecurityContract
    connector_registry: ConnectorRegistry
    connector_lifecycle: ConnectorLifecycleManager
    tool_execution_observer: ToolExecutionObserver
    tool_service: ToolService


def build_tool_runtime(
    *,
    filesystem_enabled: bool,
    filesystem_root: str | None,
    filesystem_max_read_bytes: int,
    https_enabled: bool = False,
    https_name: str = "external-api",
    https_description: str = ("Configured external HTTPS API."),
    https_base_url: str | None = None,
    https_allowed_hosts: str = "",
    https_timeout_seconds: float = 5.0,
    https_max_response_bytes: int = 1048576,
    https_bearer_token: str | None = None,
    approval_repository_instance: (PostgresApprovalRepository | None) = None,
    execution_audit_repository_instance: (PostgresExecutionAuditRepository | None) = None,
) -> ToolRuntimeComponents:
    if not isinstance(
        filesystem_enabled,
        bool,
    ):
        raise ToolRuntimeConfigurationError("filesystem_enabled must be a boolean.")

    if not isinstance(
        https_enabled,
        bool,
    ):
        raise ToolRuntimeConfigurationError("https_enabled must be a boolean.")

    connector_registry = ConnectorRegistry()

    registrations: list[ToolSecurityRegistration] = [
        ToolSecurityRegistration(
            tool=CalculatorTool(),
            required_capability=(Capability.TOOL_COMPUTE),
            decision=(ToolPolicyDecision.ALLOW),
        ),
    ]

    if filesystem_enabled:
        if (
            not isinstance(
                filesystem_root,
                str,
            )
            or not filesystem_root.strip()
        ):
            raise (
                ToolRuntimeConfigurationError(
                    "filesystem connector root is required when the connector is enabled."
                )
            )

        try:
            filesystem_connector = LocalFilesystemConnector(
                filesystem_root.strip(),
                max_read_bytes=(filesystem_max_read_bytes),
            )
        except FilesystemConnectorConfigurationError as exc:
            raise (
                ToolRuntimeConfigurationError("filesystem connector configuration is invalid.")
            ) from exc

        connector_registry.register(filesystem_connector)

        registrations.append(build_local_filesystem_tool_registration(filesystem_connector))

    if https_enabled:
        if (
            not isinstance(
                https_base_url,
                str,
            )
            or not https_base_url.strip()
        ):
            raise (
                ToolRuntimeConfigurationError(
                    "HTTPS connector base URL is required when the connector is enabled."
                )
            )

        if (
            not isinstance(
                https_allowed_hosts,
                str,
            )
            or not https_allowed_hosts.strip()
        ):
            raise (
                ToolRuntimeConfigurationError(
                    "HTTPS connector allowlist is required when the connector is enabled."
                )
            )

        allowed_hosts = tuple(
            host.strip() for host in (https_allowed_hosts.split(",")) if host.strip()
        )

        if not allowed_hosts:
            raise (
                ToolRuntimeConfigurationError(
                    "HTTPS connector allowlist is required when the connector is enabled."
                )
            )

        if https_bearer_token is not None and not isinstance(
            https_bearer_token,
            str,
        ):
            raise ToolRuntimeConfigurationError("HTTPS bearer token must be a string.")

        https_server_headers: dict[
            str,
            str,
        ] = {}

        if https_bearer_token is not None and https_bearer_token.strip():
            https_server_headers["Authorization"] = "Bearer " + https_bearer_token

        try:
            https_connector = HttpsApiConnector(
                name=https_name,
                description=https_description,
                base_url=https_base_url.strip(),
                allowed_hosts=allowed_hosts,
                timeout_seconds=https_timeout_seconds,
                max_response_bytes=https_max_response_bytes,
                server_headers=https_server_headers,
            )
        except HttpsApiConnectorConfigurationError as exc:
            raise (
                ToolRuntimeConfigurationError("HTTPS connector configuration is invalid.")
            ) from exc

        connector_registry.register(https_connector)

        registrations.append(build_https_api_tool_registration(https_connector))

    tool_security_registrations = tuple(registrations)

    tool_security_contract = build_tool_security_contract(
        tool_security_registrations,
        minimum_approval_risk=(ToolRiskLevel.MEDIUM),
    )

    connector_lifecycle = ConnectorLifecycleManager(connector_registry)

    logging_tool_execution_observer = LoggingToolExecutionObserver()

    tool_execution_observer: ToolExecutionObserver = logging_tool_execution_observer

    if execution_audit_repository_instance is not None:
        tool_execution_observer = CompositeToolExecutionObserver(
            logging_tool_execution_observer,
            PostgresToolExecutionObserver(execution_audit_repository_instance),
        )

    tool_service = ToolService(
        tool_security_contract.registry,
        observer=(tool_execution_observer),
        policy=(tool_security_contract.policy),
        approval_repository=(approval_repository_instance),
    )

    return ToolRuntimeComponents(
        tool_security_registrations=(tool_security_registrations),
        tool_security_contract=(tool_security_contract),
        connector_registry=(connector_registry),
        connector_lifecycle=(connector_lifecycle),
        tool_execution_observer=(tool_execution_observer),
        tool_service=tool_service,
    )


try:
    _runtime = build_tool_runtime(
        filesystem_enabled=settings.FILESYSTEM_CONNECTOR_ENABLED,
        filesystem_root=settings.FILESYSTEM_CONNECTOR_ROOT,
        filesystem_max_read_bytes=settings.FILESYSTEM_MAX_READ_BYTES,
        approval_repository_instance=approval_repository,
        https_enabled=settings.HTTPS_CONNECTOR_ENABLED,
        https_name=settings.HTTPS_CONNECTOR_NAME,
        https_description=settings.HTTPS_CONNECTOR_DESCRIPTION,
        https_base_url=settings.HTTPS_CONNECTOR_BASE_URL,
        https_allowed_hosts=settings.HTTPS_CONNECTOR_ALLOWED_HOSTS,
        https_timeout_seconds=settings.HTTPS_CONNECTOR_TIMEOUT_SECONDS,
        https_max_response_bytes=settings.HTTPS_CONNECTOR_MAX_RESPONSE_BYTES,
        https_bearer_token=settings.HTTPS_CONNECTOR_BEARER_TOKEN.get_secret_value()
        if settings.HTTPS_CONNECTOR_BEARER_TOKEN is not None
        else None,
        execution_audit_repository_instance=execution_audit_repository,
    )
except ToolRuntimeConfigurationError as exc:
    log_tool_runtime_configuration_error(exc)
    raise


tool_security_registrations = _runtime.tool_security_registrations

tool_security_contract = _runtime.tool_security_contract

tool_registry = tool_security_contract.registry

tool_policy = tool_security_contract.policy

connector_registry = _runtime.connector_registry

connector_lifecycle = _runtime.connector_lifecycle

tool_execution_observer = _runtime.tool_execution_observer

tool_service = _runtime.tool_service
