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
from src.connectors.lifecycle import (
    ConnectorLifecycleManager,
)
from src.connectors.registry import (
    ConnectorRegistry,
)
from src.core.settings import settings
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


class ToolRuntimeConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ToolRuntimeComponents:
    tool_security_registrations: tuple[
        ToolSecurityRegistration,
        ...,
    ]
    tool_security_contract: ToolSecurityContract
    connector_registry: ConnectorRegistry
    connector_lifecycle: ConnectorLifecycleManager
    tool_execution_observer: LoggingToolExecutionObserver
    tool_service: ToolService


def build_tool_runtime(
    *,
    filesystem_enabled: bool,
    filesystem_root: str | None,
    filesystem_max_read_bytes: int,
    approval_repository_instance: (PostgresApprovalRepository | None) = None,
) -> ToolRuntimeComponents:
    if not isinstance(
        filesystem_enabled,
        bool,
    ):
        raise ToolRuntimeConfigurationError("filesystem_enabled must be a boolean.")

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

    tool_security_registrations = tuple(registrations)

    tool_security_contract = build_tool_security_contract(
        tool_security_registrations,
        minimum_approval_risk=(ToolRiskLevel.MEDIUM),
    )

    connector_lifecycle = ConnectorLifecycleManager(connector_registry)

    tool_execution_observer = LoggingToolExecutionObserver()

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


_runtime = build_tool_runtime(
    filesystem_enabled=(settings.FILESYSTEM_CONNECTOR_ENABLED),
    filesystem_root=(settings.FILESYSTEM_CONNECTOR_ROOT),
    filesystem_max_read_bytes=(settings.FILESYSTEM_MAX_READ_BYTES),
    approval_repository_instance=(approval_repository),
)


tool_security_registrations = _runtime.tool_security_registrations

tool_security_contract = _runtime.tool_security_contract

tool_registry = tool_security_contract.registry

tool_policy = tool_security_contract.policy

connector_registry = _runtime.connector_registry

connector_lifecycle = _runtime.connector_lifecycle

tool_execution_observer = _runtime.tool_execution_observer

tool_service = _runtime.tool_service
