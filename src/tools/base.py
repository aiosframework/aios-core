from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from src.security.base import Principal


class ToolCategory(str, Enum):
    COMPUTE = "compute"
    EXTERNAL_IO = "external_io"
    FILESYSTEM = "filesystem"
    ENTERPRISE = "enterprise"
    OTHER = "other"


class ToolRiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class ToolRequest:
    arguments: Mapping[str, object] = field(default_factory=dict)
    principal: Principal | None = None
    session_id: str | None = None
    approval_id: str | None = None
    context: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    output: object
    metadata: Mapping[str, object] = field(default_factory=dict)


class Tool(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def parameters(self) -> Mapping[str, object]: ...

    @property
    def category(self) -> ToolCategory: ...

    @property
    def risk_level(self) -> ToolRiskLevel: ...

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult: ...


class ToolError(RuntimeError):
    pass
