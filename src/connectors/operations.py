from collections.abc import Iterable
from dataclasses import dataclass

from src.connectors.lifecycle import (
    ConnectorLifecycleManager,
)
from src.connectors.registry import (
    ConnectorRegistry,
)
from src.tools.security_contract import (
    ToolSecurityRegistration,
)


class ConnectorOperationsError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConnectorInventoryRecord:
    name: str
    lifecycle: str
    tool_name: str
    category: str
    risk: str


@dataclass(frozen=True)
class ConnectorReadiness:
    ready: bool
    registered: int
    started: int


def _connector_registrations(
    registrations: Iterable[ToolSecurityRegistration],
) -> dict[
    str,
    ToolSecurityRegistration,
]:
    mapped: dict[
        str,
        ToolSecurityRegistration,
    ] = {}

    for registration in registrations:
        connector_name = getattr(
            registration.tool,
            "connector_name",
            None,
        )

        if connector_name is None:
            continue

        if (
            not isinstance(
                connector_name,
                str,
            )
            or not connector_name.strip()
        ):
            raise ConnectorOperationsError("connector tool mapping is invalid.")

        normalized = connector_name.strip().lower()

        if normalized in mapped:
            raise ConnectorOperationsError("duplicate connector tool mapping.")

        mapped[normalized] = registration

    return mapped


def build_connector_inventory(
    registry: ConnectorRegistry,
    lifecycle: ConnectorLifecycleManager,
    registrations: Iterable[ToolSecurityRegistration],
) -> list[ConnectorInventoryRecord]:
    registered = set(registry.names())

    started = set(lifecycle.started_names())

    mapped = _connector_registrations(registrations)

    if not started.issubset(registered):
        raise ConnectorOperationsError("connector lifecycle state is inconsistent.")

    if set(mapped) != registered:
        raise ConnectorOperationsError("connector tool mapping is inconsistent.")

    records = []

    for name in sorted(registered):
        registration = mapped[name]
        tool = registration.tool

        records.append(
            ConnectorInventoryRecord(
                name=name,
                lifecycle=("started" if name in started else "not_started"),
                tool_name=tool.name,
                category=(tool.category.value),
                risk=(tool.risk_level.value),
            )
        )

    return records


def connector_readiness(
    registry: ConnectorRegistry,
    lifecycle: ConnectorLifecycleManager,
    registrations: Iterable[ToolSecurityRegistration],
) -> ConnectorReadiness:
    registered = set(registry.names())

    started = set(lifecycle.started_names())

    try:
        mapped = set(_connector_registrations(registrations))
    except ConnectorOperationsError:
        return ConnectorReadiness(
            ready=False,
            registered=len(registered),
            started=len(started),
        )

    ready = registered == started == mapped

    return ConnectorReadiness(
        ready=ready,
        registered=len(registered),
        started=len(started),
    )
