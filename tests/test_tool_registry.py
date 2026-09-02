from typing import ClassVar

import pytest

from src.tools.base import (
    ToolCategory,
    ToolRequest,
    ToolResult,
    ToolRiskLevel,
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
    def category(self) -> ToolCategory:
        return ToolCategory.COMPUTE

    @property
    def risk_level(self) -> ToolRiskLevel:
        return ToolRiskLevel.LOW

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
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW
    parameters: ClassVar[dict[str, object]] = {}


class MissingDescriptionTool:
    name = "missing-description"
    description = ""
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW
    parameters: ClassVar[dict[str, object]] = {}

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        return ToolResult(output=None)


class MissingParametersTool:
    name = "missing-parameters"
    description = "Invalid tool."
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW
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
        category = ToolCategory.COMPUTE
        risk_level = ToolRiskLevel.LOW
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


def test_tool_without_category_is_rejected():
    class MissingCategoryTool(FakeTool):
        category = None

    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistryError,
        match="must define a valid category",
    ):
        registry.register(
            MissingCategoryTool()
        )


def test_tool_without_risk_level_is_rejected():
    class MissingRiskLevelTool(FakeTool):
        risk_level = None

    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistryError,
        match="must define a valid risk level",
    ):
        registry.register(
            MissingRiskLevelTool()
        )


def test_tool_category_requires_enum():
    class StringCategoryTool(FakeTool):
        category = "compute"

    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistryError,
        match="must define a valid category",
    ):
        registry.register(
            StringCategoryTool()
        )


def test_tool_risk_level_requires_enum():
    class StringRiskLevelTool(FakeTool):
        risk_level = "low"

    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistryError,
        match="must define a valid risk level",
    ):
        registry.register(
            StringRiskLevelTool()
        )
