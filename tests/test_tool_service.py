from typing import ClassVar

import pytest

from src.security.base import Principal
from src.tools.base import (
    ToolCategory,
    ToolError,
    ToolRequest,
    ToolResult,
    ToolRiskLevel,
)
from src.tools.policy import (
    MetadataToolPolicy,
    RoleCapabilityToolPolicy,
    ToolCapability,
    ToolPolicyDecision,
    ToolPolicyDecisionSource,
    ToolPolicyInput,
    ToolPolicyResult,
)
from src.tools.registry import ToolRegistry
from src.tools.service import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolService,
)


def allow_policy(
    *tool_names: str,
) -> MetadataToolPolicy:
    return MetadataToolPolicy(
        tool_decisions={name: ToolPolicyDecision.ALLOW for name in tool_names}
    )


class SuccessfulTool:
    name = "calculator"
    description = "Returns a deterministic result."
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW
    parameters: ClassVar[dict[str, object]] = {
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
            output=(request.arguments["value"] * 2),
            metadata={
                "tool": self.name,
            },
        )


class FailingTool:
    name = "failing"
    description = "Always fails."
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
    }

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        raise ToolError("tool execution failed.")


class InvalidResultTool:
    name = "invalid-result"
    description = "Returns an invalid result."
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
    }

    def run(
        self,
        request: ToolRequest,
    ):
        return "invalid-result"


class BrokenTool:
    name = "broken"
    description = "Raises a programming error."
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
    }

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        raise RuntimeError("programming bug")


def test_service_runs_registered_tool():
    registry = ToolRegistry()
    registry.register(SuccessfulTool())

    service = ToolService(
        registry,
        policy=allow_policy("calculator"),
    )

    result = service.run(
        "calculator",
        ToolRequest(
            arguments={
                "value": 21,
            },
            context={
                "source": "test",
            },
        ),
    )

    assert result == ToolResult(
        output=42,
        metadata={
            "tool": "calculator",
        },
    )


def test_service_maps_unknown_tool():
    service = ToolService(ToolRegistry())

    with pytest.raises(
        ToolNotFoundError,
        match="tool not registered: missing",
    ):
        service.run(
            "missing",
            ToolRequest(),
        )


def test_service_maps_declared_tool_failure():
    registry = ToolRegistry()
    registry.register(FailingTool())

    service = ToolService(
        registry,
        policy=allow_policy("failing"),
    )

    with pytest.raises(
        ToolExecutionError,
        match="tool execution failed",
    ):
        service.run(
            "failing",
            ToolRequest(),
        )


def test_service_rejects_invalid_tool_result():
    registry = ToolRegistry()
    registry.register(InvalidResultTool())

    service = ToolService(
        registry,
        policy=allow_policy("invalid-result"),
    )

    with pytest.raises(
        ToolExecutionError,
        match="returned an invalid result",
    ):
        service.run(
            "invalid-result",
            ToolRequest(),
        )


def test_service_does_not_hide_programming_errors():
    registry = ToolRegistry()
    registry.register(BrokenTool())

    service = ToolService(
        registry,
        policy=allow_policy("broken"),
    )

    with pytest.raises(
        RuntimeError,
        match="programming bug",
    ):
        service.run(
            "broken",
            ToolRequest(),
        )


def test_service_denies_registered_tool_without_policy():
    from src.tools.service import (
        ToolAuthorizationError,
    )

    registry = ToolRegistry()
    registry.register(SuccessfulTool())

    service = ToolService(registry)

    with pytest.raises(
        ToolAuthorizationError,
        match="not authorized",
    ):
        service.run(
            "calculator",
            ToolRequest(
                arguments={
                    "value": 21,
                }
            ),
        )


def test_request_context_cannot_bypass_required_approval():
    from src.tools.service import (
        ToolApprovalRequiredError,
    )

    registry = ToolRegistry()
    registry.register(SuccessfulTool())

    service = ToolService(
        registry,
        policy=MetadataToolPolicy(
            tool_decisions={"calculator": (ToolPolicyDecision.APPROVAL_REQUIRED)}
        ),
    )

    with pytest.raises(
        ToolApprovalRequiredError,
        match="requires approval",
    ):
        service.run(
            "calculator",
            ToolRequest(
                arguments={
                    "value": 21,
                },
                context={
                    "approved": True,
                    "is_admin": True,
                },
            ),
        )


def test_policy_input_uses_registered_tool_metadata():
    class RecordingPolicy:
        def __init__(self):
            self.inputs: list[ToolPolicyInput] = []

        def evaluate(
            self,
            tool: ToolPolicyInput,
        ) -> ToolPolicyResult:
            self.inputs.append(tool)

            return ToolPolicyResult(
                decision=(ToolPolicyDecision.ALLOW),
                source=(ToolPolicyDecisionSource.TOOL),
            )

    registry = ToolRegistry()
    registry.register(SuccessfulTool())

    policy = RecordingPolicy()

    service = ToolService(
        registry,
        policy=policy,
    )

    result = service.run(
        "CALCULATOR",
        ToolRequest(
            arguments={
                "value": 21,
            },
            context={
                "name": "filesystem",
                "category": "filesystem",
                "risk_level": "high",
                "approved": True,
                "is_admin": True,
            },
        ),
    )

    assert result.output == 42

    assert policy.inputs == [
        ToolPolicyInput(
            name="calculator",
            category=ToolCategory.COMPUTE,
            risk_level=ToolRiskLevel.LOW,
        )
    ]


def test_metadata_policy_category_requires_approval():
    from src.tools.service import (
        ToolApprovalRequiredError,
    )

    class ExternalTool(SuccessfulTool):
        name = "external-tool"
        category = ToolCategory.EXTERNAL_IO
        risk_level = ToolRiskLevel.HIGH

        def __init__(self):
            self.run_calls = 0

        def run(
            self,
            request: ToolRequest,
        ) -> ToolResult:
            self.run_calls += 1
            return super().run(request)

    tool = ExternalTool()

    registry = ToolRegistry()
    registry.register(tool)

    service = ToolService(
        registry,
        policy=MetadataToolPolicy(
            category_decisions={
                ToolCategory.EXTERNAL_IO: (ToolPolicyDecision.APPROVAL_REQUIRED),
            },
            risk_decisions={
                ToolRiskLevel.HIGH: (ToolPolicyDecision.ALLOW),
            },
        ),
    )

    with pytest.raises(
        ToolApprovalRequiredError,
        match="requires approval",
    ):
        service.run(
            "external-tool",
            ToolRequest(
                arguments={
                    "value": 21,
                }
            ),
        )

    assert tool.run_calls == 0


def test_metadata_policy_uses_trusted_risk_not_context():
    from src.tools.service import (
        ToolAuthorizationError,
    )

    class HighRiskTool(SuccessfulTool):
        name = "high-risk-tool"
        category = ToolCategory.OTHER
        risk_level = ToolRiskLevel.HIGH

        def __init__(self):
            self.run_calls = 0

        def run(
            self,
            request: ToolRequest,
        ) -> ToolResult:
            self.run_calls += 1
            return super().run(request)

    tool = HighRiskTool()

    registry = ToolRegistry()
    registry.register(tool)

    service = ToolService(
        registry,
        policy=MetadataToolPolicy(
            risk_decisions={
                ToolRiskLevel.HIGH: (ToolPolicyDecision.DENY),
                ToolRiskLevel.LOW: (ToolPolicyDecision.ALLOW),
            },
        ),
    )

    with pytest.raises(
        ToolAuthorizationError,
        match="not authorized",
    ):
        service.run(
            "high-risk-tool",
            ToolRequest(
                arguments={
                    "value": 21,
                },
                context={
                    "risk_level": "low",
                    "category": "compute",
                    "approved": True,
                    "is_admin": True,
                },
            ),
        )

    assert tool.run_calls == 0


def test_context_cannot_grant_tool_execute_capability():
    from src.tools.service import (
        ToolAuthorizationError,
    )

    registry = ToolRegistry()
    registry.register(SuccessfulTool())

    service = ToolService(
        registry,
        policy=RoleCapabilityToolPolicy(
            allow_policy("calculator"),
            role_capabilities={
                "operator": frozenset(
                    {
                        ToolCapability.EXECUTE,
                    }
                ),
            },
        ),
    )

    with pytest.raises(
        ToolAuthorizationError,
        match="not authorized",
    ):
        service.run(
            "calculator",
            ToolRequest(
                arguments={
                    "value": 21,
                },
                principal=Principal(
                    subject="viewer-user",
                    roles=frozenset({"viewer"}),
                ),
                context={
                    "role": "operator",
                    "roles": ["operator"],
                    "capability": "tool.execute",
                    "is_admin": True,
                    "approved": True,
                },
            ),
        )


def test_trusted_operator_can_pass_capability_gate():
    registry = ToolRegistry()
    registry.register(SuccessfulTool())

    service = ToolService(
        registry,
        policy=RoleCapabilityToolPolicy(
            allow_policy("calculator"),
            role_capabilities={
                "operator": frozenset(
                    {
                        ToolCapability.EXECUTE,
                    }
                ),
            },
        ),
    )

    result = service.run(
        "calculator",
        ToolRequest(
            arguments={
                "value": 21,
            },
            principal=Principal(
                subject="operator-user",
                roles=frozenset({"operator"}),
            ),
            context={
                "role": "viewer",
            },
        ),
    )

    assert result.output == 42
