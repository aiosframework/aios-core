from typing import ClassVar

import pytest

from src.tools.base import (
    ToolError,
    ToolRequest,
    ToolResult,
)
from src.tools.registry import ToolRegistry
from src.tools.service import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolService,
)


class SuccessfulTool:
    name = "calculator"
    description = "Returns a deterministic result."
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
        "properties": {
            "value": {
                "type": "integer",
            }
        },
        "required": ["value"],
    }

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        return ToolResult(
            output=(
                request.arguments["value"]
                * 2
            ),
            metadata={
                "tool": self.name,
            },
        )


class FailingTool:
    name = "failing"
    description = "Always fails."
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
    }

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        raise ToolError(
            "tool execution failed."
        )


class InvalidResultTool:
    name = "invalid-result"
    description = "Returns an invalid result."
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
    }

    def run(
        self,
        request: ToolRequest,
    ):
        return "invalid-result"


class BrokenTool:
    name = "broken"
    description = "Raises a programming error."
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
    }

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        raise RuntimeError(
            "programming bug"
        )


def test_service_runs_registered_tool():
    registry = ToolRegistry()
    registry.register(
        SuccessfulTool()
    )

    service = ToolService(registry)

    result = service.run(
        "calculator",
        ToolRequest(
            arguments={
                "value": 21,
            },
            context={
                "source": "test",
            },
        ),
    )

    assert result == ToolResult(
        output=42,
        metadata={
            "tool": "calculator",
        },
    )


def test_service_maps_unknown_tool():
    service = ToolService(
        ToolRegistry()
    )

    with pytest.raises(
        ToolNotFoundError,
        match="tool not registered: missing",
    ):
        service.run(
            "missing",
            ToolRequest(),
        )


def test_service_maps_declared_tool_failure():
    registry = ToolRegistry()
    registry.register(
        FailingTool()
    )

    service = ToolService(registry)

    with pytest.raises(
        ToolExecutionError,
        match="tool execution failed",
    ):
        service.run(
            "failing",
            ToolRequest(),
        )


def test_service_rejects_invalid_tool_result():
    registry = ToolRegistry()
    registry.register(
        InvalidResultTool()
    )

    service = ToolService(registry)

    with pytest.raises(
        ToolExecutionError,
        match="returned an invalid result",
    ):
        service.run(
            "invalid-result",
            ToolRequest(),
        )


def test_service_does_not_hide_programming_errors():
    registry = ToolRegistry()
    registry.register(
        BrokenTool()
    )

    service = ToolService(registry)

    with pytest.raises(
        RuntimeError,
        match="programming bug",
    ):
        service.run(
            "broken",
            ToolRequest(),
        )
