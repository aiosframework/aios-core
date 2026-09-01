from src.tools.base import (
    ToolError,
    ToolRequest,
    ToolResult,
)
from src.tools.registry import (
    ToolRegistry,
    ToolRegistryError,
)


class ToolServiceError(RuntimeError):
    pass


class ToolNotFoundError(ToolServiceError):
    pass


class ToolExecutionError(ToolServiceError):
    pass


class ToolService:
    def __init__(
        self,
        registry: ToolRegistry,
    ):
        self.registry = registry

    def run(
        self,
        name: str,
        request: ToolRequest,
    ) -> ToolResult:
        try:
            tool = self.registry.get(name)
        except ToolRegistryError as exc:
            raise ToolNotFoundError(
                str(exc)
            ) from exc

        try:
            result = tool.run(request)
        except ToolError as exc:
            raise ToolExecutionError(
                str(exc)
            ) from exc

        if not isinstance(result, ToolResult):
            raise ToolExecutionError(
                f"tool '{name.strip().lower()}' "
                "returned an invalid result."
            )

        return result
