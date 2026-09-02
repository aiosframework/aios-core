from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol


class ConnectorError(RuntimeError):
    pass


class ConnectorExecutionError(ConnectorError):
    pass


@dataclass(frozen=True)
class ConnectorRequest:
    arguments: Mapping[
        str,
        object,
    ] = field(default_factory=dict)


@dataclass(frozen=True)
class ConnectorResult:
    output: object


class Connector(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    def start(self) -> None: ...

    def close(self) -> None: ...

    def invoke(
        self,
        request: ConnectorRequest,
    ) -> ConnectorResult: ...
