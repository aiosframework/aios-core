from src.tools.calculator import CalculatorTool
from src.tools.observability import (
    LoggingToolExecutionObserver,
)
from src.tools.policy import (
    MetadataToolPolicy,
    ToolPolicyDecision,
)
from src.tools.registry import ToolRegistry
from src.tools.service import ToolService

tool_registry = ToolRegistry()

tool_registry.register(
    CalculatorTool()
)

tool_execution_observer = (
    LoggingToolExecutionObserver()
)

tool_policy = MetadataToolPolicy(
    tool_decisions={
        "calculator": (
            ToolPolicyDecision.ALLOW
        ),
    }
)

tool_service = ToolService(
    tool_registry,
    observer=tool_execution_observer,
    policy=tool_policy,
)
