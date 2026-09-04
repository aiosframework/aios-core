from contextlib import suppress

from src.connectors.base import (
    Connector,
    ConnectorError,
)
from src.connectors.registry import (
    ConnectorRegistry,
)


class ConnectorLifecycleError(RuntimeError):
    pass


class ConnectorLifecycleManager:
    def __init__(
        self,
        registry: ConnectorRegistry,
    ):
        self._registry = registry
        self._started: list[Connector] = []

    @property
    def started(self) -> bool:
        return bool(self._started)

    def started_names(self) -> list[str]:
        return sorted(connector.name for connector in self._started)

    def start(self) -> None:
        if self._started:
            return

        started: list[Connector] = []

        try:
            for name in self._registry.names():
                connector = self._registry.get(name)

                connector.start()

                started.append(connector)
        except ConnectorError as exc:
            for connector in reversed(started):
                with suppress(ConnectorError):
                    connector.close()

            raise ConnectorLifecycleError("Connector startup failed.") from exc

        self._started = started

    def close(self) -> None:
        failures: list[ConnectorError] = []

        for connector in reversed(self._started):
            try:
                connector.close()
            except ConnectorError as exc:
                failures.append(exc)

        self._started = []

        if failures:
            raise ConnectorLifecycleError("Connector shutdown failed.") from failures[0]
