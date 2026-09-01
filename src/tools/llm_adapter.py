from src.llm.gateway import LLMToolDefinition
from src.tools.registry import ToolRegistry


class LLMToolAdapter:
    def __init__(
        self,
        registry: ToolRegistry,
    ):
        self.registry = registry

    def definitions(
        self,
    ) -> list[LLMToolDefinition]:
        definitions = []

        for name in self.registry.names():
            tool = self.registry.get(name)

            definitions.append(
                LLMToolDefinition(
                    name=name,
                    description=tool.description,
                    parameters=dict(
                        tool.parameters
                    ),
                )
            )

        return definitions
