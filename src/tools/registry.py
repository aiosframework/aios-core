from collections.abc import Mapping

from src.tools.base import (
    Tool,
    ToolCategory,
    ToolRiskLevel,
)


class ToolRegistryError(RuntimeError):
    pass


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    @staticmethod
    def _normalize_name(
        name: str,
    ) -> str:
        normalized = name.strip().lower()

        if not normalized:
            raise ToolRegistryError(
                "tool name must not be empty."
            )

        return normalized

    def register(
        self,
        tool: Tool,
    ) -> None:
        name = self._normalize_name(
            tool.name
        )

        if not callable(
            getattr(tool, "run", None)
        ):
            raise ToolRegistryError(
                f"tool '{name}' must implement run()."
            )

        description = getattr(
            tool,
            "description",
            None,
        )

        if (
            not isinstance(description, str)
            or not description.strip()
        ):
            raise ToolRegistryError(
                f"tool '{name}' must have a description."
            )

        parameters = getattr(
            tool,
            "parameters",
            None,
        )

        if not isinstance(parameters, Mapping):
            raise ToolRegistryError(
                f"tool '{name}' must define parameters."
            )

        category = getattr(
            tool,
            "category",
            None,
        )

        if not isinstance(
            category,
            ToolCategory,
        ):
            raise ToolRegistryError(
                f"tool '{name}' must define a valid category."
            )

        risk_level = getattr(
            tool,
            "risk_level",
            None,
        )

        if not isinstance(
            risk_level,
            ToolRiskLevel,
        ):
            raise ToolRegistryError(
                f"tool '{name}' must define a valid risk level."
            )

        if name in self._tools:
            raise ToolRegistryError(
                f"tool already registered: {name}"
            )

        self._tools[name] = tool

    def get(
        self,
        name: str,
    ) -> Tool:
        normalized = self._normalize_name(
            name
        )

        try:
            return self._tools[normalized]
        except KeyError as exc:
            raise ToolRegistryError(
                f"tool not registered: {normalized}"
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._tools)

    @property
    def count(self) -> int:
        return len(self._tools)
