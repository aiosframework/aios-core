from src.tools.calculator import CalculatorTool
from src.tools.registry import ToolRegistry
from src.tools.service import ToolService

tool_registry = ToolRegistry()

tool_registry.register(
    CalculatorTool()
)

tool_service = ToolService(
    tool_registry
)
