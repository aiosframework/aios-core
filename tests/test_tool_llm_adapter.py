from types import MappingProxyType

from src.llm.gateway import LLMToolDefinition
from src.tools.base import (
    ToolCategory,
    ToolRequest,
    ToolResult,
    ToolRiskLevel,
)
from src.tools.llm_adapter import LLMToolAdapter
from src.tools.registry import ToolRegistry


class FakeTool:
    def __init__(
        self,
        name: str,
        description: str,
    ):
        self._name = name
        self._description = description

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.COMPUTE

    @property
    def risk_level(self) -> ToolRiskLevel:
        return ToolRiskLevel.LOW

    @property
    def parameters(self):
        return MappingProxyType(
            {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                    }
                },
                "required": [
                    "value",
                ],
            }
        )

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        return ToolResult(
            output=request.arguments.get(
                "value"
            )
        )


def test_adapter_returns_empty_definitions():
    adapter = LLMToolAdapter(
        ToolRegistry()
    )

    assert adapter.definitions() == []


def test_adapter_converts_registered_tool():
    registry = ToolRegistry()

    registry.register(
        FakeTool(
            name="calculator",
            description="Performs arithmetic.",
        )
    )

    adapter = LLMToolAdapter(
        registry
    )

    assert adapter.definitions() == [
        LLMToolDefinition(
            name="calculator",
            description="Performs arithmetic.",
            parameters={
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                    }
                },
                "required": [
                    "value",
                ],
            },
        )
    ]


def test_adapter_definitions_are_sorted_by_tool_name():
    registry = ToolRegistry()

    registry.register(
        FakeTool(
            name="zeta",
            description="Zeta tool.",
        )
    )

    registry.register(
        FakeTool(
            name="alpha",
            description="Alpha tool.",
        )
    )

    adapter = LLMToolAdapter(
        registry
    )

    assert [
        definition.name
        for definition in adapter.definitions()
    ] == [
        "alpha",
        "zeta",
    ]


def test_adapter_accepts_mapping_parameters():
    registry = ToolRegistry()

    registry.register(
        FakeTool(
            name="mapping-tool",
            description="Mapping tool.",
        )
    )

    definition = (
        LLMToolAdapter(
            registry
        )
        .definitions()[0]
    )

    assert isinstance(
        definition.parameters,
        dict,
    )

    assert definition.parameters[
        "type"
    ] == "object"
