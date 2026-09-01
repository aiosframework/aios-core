from typing import ClassVar

import pytest

from src.tools.base import (
    ToolRequest,
    ToolResult,
)
from src.tools.registry import (
    ToolRegistry,
    ToolRegistryError,
)


class FakeTool:
    def __init__(
        self,
        name: str = "calculator",
    ):
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "Performs a deterministic test operation."

    @property
    def parameters(self) -> dict[str, object]:
        return {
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
            output=request.arguments["value"]
        )


class MissingRunTool:
    name = "missing-run"
    description = "Invalid tool."
    parameters: ClassVar[dict[str, object]] = {}


class MissingDescriptionTool:
    name = "missing-description"
    description = ""
    parameters: ClassVar[dict[str, object]] = {}

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        return ToolResult(output=None)


class MissingParametersTool:
    name = "missing-parameters"
    description = "Invalid tool."
    parameters = None

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        return ToolResult(output=None)


def test_registry_starts_empty():
    registry = ToolRegistry()

    assert registry.count == 0
    assert registry.names() == []


def test_register_and_get_tool():
    registry = ToolRegistry()
    tool = FakeTool()

    registry.register(tool)

    assert registry.count == 1
    assert registry.get(
        "calculator"
    ) is tool


def test_tool_names_are_normalized():
    registry = ToolRegistry()
    tool = FakeTool(
        " Calculator "
    )

    registry.register(tool)

    assert registry.names() == [
        "calculator"
    ]

    assert registry.get(
        "CALCULATOR"
    ) is tool


def test_duplicate_tool_is_rejected():
    registry = ToolRegistry()

    registry.register(
        FakeTool("calculator")
    )

    with pytest.raises(
        ToolRegistryError,
        match="tool already registered: calculator",
    ):
        registry.register(
            FakeTool("CALCULATOR")
        )


def test_unknown_tool_is_rejected():
    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistryError,
        match="tool not registered: missing",
    ):
        registry.get("missing")


def test_empty_tool_name_is_rejected():
    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistryError,
        match="tool name must not be empty",
    ):
        registry.register(
            FakeTool("   ")
        )


def test_tool_without_run_is_rejected():
    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistryError,
        match="must implement run",
    ):
        registry.register(
            MissingRunTool()
        )


def test_tool_without_description_is_rejected():
    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistryError,
        match="must have a description",
    ):
        registry.register(
            MissingDescriptionTool()
        )


def test_tool_without_parameters_is_rejected():
    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistryError,
        match="must define parameters",
    ):
        registry.register(
            MissingParametersTool()
        )


def test_tool_parameters_accept_mapping():
    from types import MappingProxyType

    class MappingParametersTool:
        name = "mapping-tool"
        description = "Uses a read-only parameter mapping."
        parameters = MappingProxyType(
            {
                "type": "object",
            }
        )

        def run(
            self,
            request: ToolRequest,
        ) -> ToolResult:
            return ToolResult(
                output=None
            )

    registry = ToolRegistry()

    registry.register(
        MappingParametersTool()
    )

    assert registry.names() == [
        "mapping-tool"
    ]
