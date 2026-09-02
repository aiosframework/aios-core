from src.tools.base import (
    ToolCategory,
    ToolError,
    ToolRequest,
    ToolResult,
    ToolRiskLevel,
)


class CalculatorTool:
    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return (
            "Performs basic arithmetic operations "
            "on two numbers."
        )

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
                "operation": {
                    "type": "string",
                    "enum": [
                        "add",
                        "subtract",
                        "multiply",
                        "divide",
                    ],
                },
                "a": {
                    "type": "number",
                },
                "b": {
                    "type": "number",
                },
            },
            "required": [
                "operation",
                "a",
                "b",
            ],
            "additionalProperties": False,
        }

    @staticmethod
    def _number(
        value: object,
        argument_name: str,
    ) -> int | float:
        if (
            isinstance(value, bool)
            or not isinstance(
                value,
                (int, float),
            )
        ):
            raise ToolError(
                f"'{argument_name}' must be a number."
            )

        return value

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        operation = request.arguments.get(
            "operation"
        )

        if not isinstance(operation, str):
            raise ToolError(
                "'operation' must be a string."
            )

        a = self._number(
            request.arguments.get("a"),
            "a",
        )
        b = self._number(
            request.arguments.get("b"),
            "b",
        )

        if operation == "add":
            output = a + b
        elif operation == "subtract":
            output = a - b
        elif operation == "multiply":
            output = a * b
        elif operation == "divide":
            if b == 0:
                raise ToolError(
                    "division by zero is not allowed."
                )

            output = a / b
        else:
            raise ToolError(
                f"unsupported operation: {operation}"
            )

        return ToolResult(
            output=output,
            metadata={
                "tool": self.name,
                "operation": operation,
            },
        )
