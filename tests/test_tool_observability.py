import logging
from typing import ClassVar

import pytest

from src.tools.base import (
    ToolCategory,
    ToolError,
    ToolRequest,
    ToolResult,
    ToolRiskLevel,
)
from src.tools.observability import (
    LoggingToolExecutionObserver,
    ToolExecutionEvent,
)
from src.tools.policy import (
    MetadataToolPolicy,
    ToolPolicyDecision,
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


class RecordingObserver:
    def __init__(self):
        self.events = []

    def record(
        self,
        event: ToolExecutionEvent,
    ) -> None:
        self.events.append(event)


class FailingObserver:
    def record(
        self,
        event: ToolExecutionEvent,
    ) -> None:
        raise RuntimeError("observer failure")


class SecretTool:
    name = "secret-tool"
    description = "Deterministic test tool."
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
    }

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        return ToolResult(output="SECRET_OUTPUT_VALUE")


class DeclaredFailureTool:
    name = "declared-failure"
    description = "Fails normally."
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
    }

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        raise ToolError("declared failure")


class BrokenTool:
    name = "broken"
    description = "Raises programming error."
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


def registry_with(tool):
    registry = ToolRegistry()
    registry.register(tool)
    return registry


def test_observer_records_success_metadata():
    observer = RecordingObserver()

    service = ToolService(
        registry_with(SecretTool()),
        observer=observer,
        policy=allow_policy("secret-tool"),
    )

    service.run(
        "secret-tool",
        ToolRequest(arguments={"value": ("SECRET_ARGUMENT_VALUE")}),
        session_present=True,
    )

    assert len(observer.events) == 1

    event = observer.events[0]

    assert event.tool_name == ("secret-tool")
    assert event.duration_ms >= 0
    assert event.success is True
    assert event.error_type is None
    assert event.session_present is True


def test_observer_records_declared_failure():
    observer = RecordingObserver()

    service = ToolService(
        registry_with(DeclaredFailureTool()),
        observer=observer,
        policy=allow_policy("declared-failure"),
    )

    with pytest.raises(
        ToolExecutionError,
        match="declared failure",
    ):
        service.run(
            "declared-failure",
            ToolRequest(),
        )

    assert observer.events[0].success is False
    assert observer.events[0].error_type == "ToolExecutionError"


def test_observer_records_unknown_tool():
    observer = RecordingObserver()

    service = ToolService(
        ToolRegistry(),
        observer=observer,
    )

    with pytest.raises(
        ToolNotFoundError,
        match="tool not registered",
    ):
        service.run(
            "missing",
            ToolRequest(),
        )

    assert observer.events[0].tool_name == "<unknown>"
    assert "missing" not in repr(observer.events[0])
    assert observer.events[0].error_type == "ToolNotFoundError"


def test_observer_records_programming_error():
    observer = RecordingObserver()

    service = ToolService(
        registry_with(BrokenTool()),
        observer=observer,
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

    assert observer.events[0].error_type == "RuntimeError"


def test_observer_failure_does_not_break_tool():
    service = ToolService(
        registry_with(SecretTool()),
        observer=FailingObserver(),
        policy=allow_policy("secret-tool"),
    )

    result = service.run(
        "secret-tool",
        ToolRequest(),
    )

    assert result.output == ("SECRET_OUTPUT_VALUE")


def test_logging_observer_does_not_log_payloads(
    caplog,
):
    service = ToolService(
        registry_with(SecretTool()),
        observer=(LoggingToolExecutionObserver()),
        policy=allow_policy("secret-tool"),
    )

    with caplog.at_level(
        logging.INFO,
        logger="aios.tools",
    ):
        service.run(
            "secret-tool",
            ToolRequest(arguments={"value": ("SECRET_ARGUMENT_VALUE")}),
            session_present=True,
        )

    assert "tool=secret-tool" in (caplog.text)
    assert "success=True" in caplog.text
    assert "session_present=True" in caplog.text

    assert "SECRET_ARGUMENT_VALUE" not in caplog.text
    assert "SECRET_OUTPUT_VALUE" not in caplog.text


def test_observer_records_policy_metadata_on_success():
    observer = RecordingObserver()

    service = ToolService(
        registry_with(SecretTool()),
        observer=observer,
        policy=allow_policy("secret-tool"),
    )

    service.run(
        "secret-tool",
        ToolRequest(
            arguments={
                "value": "safe-test-value",
            }
        ),
    )

    assert len(observer.events) == 1

    event = observer.events[0]

    assert event.policy_decision == "allow"
    assert event.policy_source == "tool"


def test_observer_records_default_policy_denial():
    from src.tools.service import (
        ToolAuthorizationError,
    )

    observer = RecordingObserver()

    service = ToolService(
        registry_with(SecretTool()),
        observer=observer,
    )

    with pytest.raises(
        ToolAuthorizationError,
        match="not authorized",
    ):
        service.run(
            "secret-tool",
            ToolRequest(),
        )

    assert len(observer.events) == 1

    event = observer.events[0]

    assert event.policy_decision == "deny"
    assert event.policy_source == "default"


def test_observer_records_approval_required_policy_metadata():
    from src.tools.policy import (
        MetadataToolPolicy,
        ToolPolicyDecision,
    )
    from src.tools.service import (
        ToolApprovalRequiredError,
    )

    observer = RecordingObserver()

    service = ToolService(
        registry_with(SecretTool()),
        observer=observer,
        policy=MetadataToolPolicy(
            tool_decisions={
                "secret-tool": (ToolPolicyDecision.APPROVAL_REQUIRED),
            }
        ),
    )

    with pytest.raises(
        ToolApprovalRequiredError,
        match="requires approval",
    ):
        service.run(
            "secret-tool",
            ToolRequest(),
        )

    assert len(observer.events) == 1

    event = observer.events[0]

    assert event.success is False
    assert event.error_type == "ToolApprovalRequiredError"
    assert event.policy_decision == "approval_required"
    assert event.policy_source == "tool"


def test_observer_records_explicit_policy_denial():
    from src.tools.policy import (
        MetadataToolPolicy,
        ToolPolicyDecision,
    )
    from src.tools.service import (
        ToolAuthorizationError,
    )

    observer = RecordingObserver()

    service = ToolService(
        registry_with(SecretTool()),
        observer=observer,
        policy=MetadataToolPolicy(
            tool_decisions={
                "secret-tool": (ToolPolicyDecision.DENY),
            }
        ),
    )

    with pytest.raises(
        ToolAuthorizationError,
        match="not authorized",
    ):
        service.run(
            "secret-tool",
            ToolRequest(),
        )

    assert len(observer.events) == 1

    event = observer.events[0]

    assert event.success is False
    assert event.error_type == "ToolAuthorizationError"
    assert event.policy_decision == "deny"
    assert event.policy_source == "tool"


def test_observer_records_no_policy_metadata_for_unknown_tool():
    from src.tools.policy import (
        MetadataToolPolicy,
        ToolPolicyDecision,
    )
    from src.tools.service import (
        ToolNotFoundError,
    )

    observer = RecordingObserver()

    service = ToolService(
        ToolRegistry(),
        observer=observer,
        policy=MetadataToolPolicy(
            tool_decisions={
                "missing-tool": (ToolPolicyDecision.ALLOW),
            }
        ),
    )

    with pytest.raises(
        ToolNotFoundError,
    ):
        service.run(
            "missing-tool",
            ToolRequest(),
        )

    assert len(observer.events) == 1

    event = observer.events[0]

    assert event.success is False
    assert event.error_type == "ToolNotFoundError"
    assert event.policy_decision is None
    assert event.policy_source is None


def test_unknown_tool_observer_uses_safe_placeholder():
    import pytest

    from src.tools.base import (
        ToolRequest,
    )
    from src.tools.registry import (
        ToolRegistry,
    )
    from src.tools.service import (
        ToolNotFoundError,
        ToolService,
    )

    observer = RecordingObserver()

    service = ToolService(
        ToolRegistry(),
        observer=observer,
    )

    requested_name = "CLIENT_SUPPLIED_PRIVATE_TOOL_NAME"

    with pytest.raises(ToolNotFoundError):
        service.run(
            requested_name,
            ToolRequest(),
        )

    assert len(observer.events) == 1

    event = observer.events[0]

    assert event.tool_name == "<unknown>"

    assert requested_name.lower() not in repr(event).lower()


def test_unknown_tool_logging_does_not_emit_requested_name(
    caplog,
):
    import logging

    import pytest

    from src.tools.base import (
        ToolRequest,
    )
    from src.tools.observability import (
        LoggingToolExecutionObserver,
    )
    from src.tools.registry import (
        ToolRegistry,
    )
    from src.tools.service import (
        ToolNotFoundError,
        ToolService,
    )

    requested_name = "CLIENT_SUPPLIED_AUDIT_MARKER"

    service = ToolService(
        ToolRegistry(),
        observer=(LoggingToolExecutionObserver()),
    )

    with caplog.at_level(logging.INFO), pytest.raises(ToolNotFoundError):
        service.run(
            requested_name,
            ToolRequest(),
        )

    log_text = caplog.text.lower()

    assert requested_name.lower() not in log_text

    assert "tool=<unknown>" in log_text
