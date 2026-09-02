from src.approvals.runtime import (
    approval_repository,
)
from src.security.authorization import (
    Capability,
)
from src.tools.base import (
    ToolRiskLevel,
)
from src.tools.calculator import (
    CalculatorTool,
)
from src.tools.observability import (
    LoggingToolExecutionObserver,
)
from src.tools.policy import (
    ToolPolicyDecision,
)
from src.tools.security_contract import (
    ToolSecurityRegistration,
    build_tool_security_contract,
)
from src.tools.service import ToolService

tool_security_registrations = (
    ToolSecurityRegistration(
        tool=CalculatorTool(),
        required_capability=(Capability.TOOL_COMPUTE),
        decision=(ToolPolicyDecision.ALLOW),
    ),
)


tool_security_contract = build_tool_security_contract(
    tool_security_registrations,
    minimum_approval_risk=(ToolRiskLevel.MEDIUM),
)


tool_registry = tool_security_contract.registry

tool_policy = tool_security_contract.policy


tool_execution_observer = LoggingToolExecutionObserver()


tool_service = ToolService(
    tool_registry,
    observer=tool_execution_observer,
    policy=tool_policy,
    approval_repository=(approval_repository),
)
