from src.tools.calculator import CalculatorTool
from src.tools.registry import ToolRegistry

tool_registry = ToolRegistry()

tool_registry.register(
    CalculatorTool()
)
