from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ToolRequest:
    arguments: Mapping[str, object] = field(
        default_factory=dict
    )
    context: Mapping[str, object] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class ToolResult:
    output: object
    metadata: Mapping[str, object] = field(
        default_factory=dict
    )


class Tool(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def parameters(self) -> Mapping[str, object]: ...

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult: ...


class ToolError(RuntimeError):
    pass
