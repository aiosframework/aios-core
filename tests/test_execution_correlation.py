from dataclasses import dataclass
from typing import ClassVar
from uuid import UUID, uuid4

import pytest

import src.tools.observability as observability_module
from src.agents.base import AgentRequest
from src.core.execution import ExecutionContext
from src.core.models import (
    AgentRunRequest,
    ApprovalAuditItem,
    ChatRequest,
)
from src.security.authorization import (
    Capability,
)
from src.security.base import (
    Principal,
)
from src.tools.base import (
    ToolCategory,
    ToolRequest,
    ToolResult,
    ToolRiskLevel,
)
from src.tools.observability import (
    LoggingToolExecutionObserver,
    ToolExecutionEvent,
)
from src.tools.policy import (
    ToolPolicyDecision,
)
from src.tools.security_contract import (
    ToolSecurityRegistration,
    build_tool_security_contract,
)
from src.tools.service import (
    ToolApprovalRequiredError,
    ToolService,
)


class CorrelatedTool:
    name = "correlated-tool"
    description = "Synthetic correlated tool."
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    category = ToolCategory.OTHER
    risk_level = ToolRiskLevel.HIGH

    @staticmethod
    def run(
        request: ToolRequest,
    ) -> ToolResult:
        return ToolResult(
            output={
                "ok": True,
            }
        )


@dataclass
class FakeApproval:
    approval_id: str
    execution_id: str


class CorrelationApprovalRepository:
    def __init__(self):
        self.record = FakeApproval(
            approval_id=str(uuid4()),
            execution_id=str(uuid4()),
        )

    def create(
        self,
        **kwargs,
    ):
        return self.record

    def consume(
        self,
        **kwargs,
    ):
        assert kwargs["approval_id"] == self.record.approval_id

        return self.record


class CaptureObserver:
    def __init__(self):
        self.events = []

    def record(
        self,
        event,
    ):
        self.events.append(event)


def build_service(
    observer,
    repository,
):
    registration = ToolSecurityRegistration(
        tool=CorrelatedTool(),
        required_capability=(Capability.TOOL_OTHER),
        decision=(ToolPolicyDecision.APPROVAL_REQUIRED),
    )

    contract = build_tool_security_contract(
        [registration],
        minimum_approval_risk=(ToolRiskLevel.MEDIUM),
    )

    return ToolService(
        contract.registry,
        observer=observer,
        policy=contract.policy,
        approval_repository=(repository),
    )


def operator_request(
    *,
    approval_id=None,
):
    return ToolRequest(
        arguments={},
        principal=Principal(
            subject=("correlation-operator"),
            roles=frozenset({"operator"}),
        ),
        session_id=("correlation-session"),
        approval_id=approval_id,
        context={},
    )


def test_approval_retry_reuses_persisted_execution_id():
    observer = CaptureObserver()
    repository = CorrelationApprovalRepository()

    service = build_service(
        observer,
        repository,
    )

    with pytest.raises(
        ToolApprovalRequiredError,
    ) as required:
        service.run(
            "correlated-tool",
            operator_request(),
            session_present=True,
        )

    assert required.value.approval_id == repository.record.approval_id

    assert required.value.execution_id == repository.record.execution_id

    assert len(observer.events) == 1

    initial_event = observer.events[0]

    assert initial_event.execution_id == repository.record.execution_id

    assert initial_event.error_type == "ToolApprovalRequiredError"

    service.run(
        "correlated-tool",
        operator_request(approval_id=(repository.record.approval_id)),
        session_present=True,
    )

    assert len(observer.events) == 2

    retry_event = observer.events[1]

    assert retry_event.success is True

    assert retry_event.execution_id == initial_event.execution_id

    assert retry_event.execution_id != repository.record.approval_id

    UUID(retry_event.execution_id)


def test_execution_event_contains_safe_correlation_only():
    fields = set(ToolExecutionEvent.__dataclass_fields__)

    assert "execution_id" in fields

    for forbidden in (
        "message",
        "prompt",
        "arguments",
        "context",
        "headers",
        "credentials",
        "token",
        "url",
        "path",
    ):
        assert forbidden not in fields


def test_logging_observer_uses_structured_execution_id(
    monkeypatch,
):
    execution_id = str(uuid4())

    captured = {}

    def fake_info(
        message,
        *args,
        **kwargs,
    ):
        captured["message"] = message
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(
        observability_module.logger,
        "info",
        fake_info,
    )

    event = ToolExecutionEvent(
        tool_name="safe-tool",
        duration_ms=1.0,
        success=True,
        error_type=None,
        session_present=False,
        execution_id=(execution_id),
    )

    LoggingToolExecutionObserver().record(event)

    assert captured

    extra = captured["kwargs"]["extra"]

    assert extra == {
        "execution_id": execution_id,
    }

    # Correlation stays structured.
    # It is not embedded into the
    # human-readable log message.
    assert execution_id not in captured["message"]

    assert all(execution_id not in str(value) for value in captured["args"])


def test_observer_failure_does_not_leak_exception_message(
    caplog,
):
    secret = "synthetic-observer-secret"

    class FailingObserver:
        @staticmethod
        def record(event):
            raise RuntimeError(secret)

    repository = CorrelationApprovalRepository()

    service = build_service(
        FailingObserver(),
        repository,
    )

    with pytest.raises(
        ToolApprovalRequiredError,
    ):
        service.run(
            "correlated-tool",
            operator_request(),
        )

    assert secret not in (caplog.text)

    assert "Tool execution observer failed." in caplog.text


def test_client_request_models_have_no_execution_authority():
    for model in (
        AgentRunRequest,
        ChatRequest,
    ):
        fields = set(model.model_fields)

        assert "execution_id" not in fields

        assert "correlation_id" not in fields

        assert "trace_id" not in fields

        assert "request_id" not in fields


def test_approval_inventory_does_not_expose_execution_id():
    fields = set(ApprovalAuditItem.model_fields)

    assert "execution_id" not in fields


def test_execution_id_is_not_approval_id():
    repository = CorrelationApprovalRepository()

    assert repository.record.execution_id != repository.record.approval_id


def test_execution_correlation_migration_is_fail_closed():
    from pathlib import Path

    source = Path("migrations/0006_add_approval_execution_correlation.sql").read_text().lower()
    assert "execution_id uuid" in source
    assert "gen_random_uuid()" in source
    assert "set not null" in source
    assert "create index" in source
    assert "execution_id <> approval_id" in source
    assert "create unique index" not in source


def test_agent_execution_context_is_server_owned():
    attacker_value = "client-controlled-execution"

    request = AgentRequest(
        message="synthetic",
        session_id=None,
        principal=None,
        approval_id=None,
        context={
            "execution_id": (attacker_value),
        },
    )

    UUID(request.execution_context.execution_id)

    assert request.execution_context.execution_id != attacker_value


def test_approval_flow_adopts_persisted_execution_id():
    observer = CaptureObserver()

    repository = CorrelationApprovalRepository()

    service = build_service(
        observer,
        repository,
    )

    initial_context = ExecutionContext()

    with pytest.raises(
        ToolApprovalRequiredError,
    ):
        service.run(
            "correlated-tool",
            operator_request(),
            session_present=True,
            execution_context=(initial_context),
        )

    persisted = repository.record.execution_id

    assert initial_context.execution_id == persisted

    assert observer.events[-1].execution_id == persisted

    retry_context = ExecutionContext()

    service.run(
        "correlated-tool",
        operator_request(approval_id=(repository.record.approval_id)),
        session_present=True,
        execution_context=(retry_context),
    )

    assert retry_context.execution_id == persisted

    assert observer.events[-1].execution_id == persisted


def test_untrusted_tool_context_cannot_override_execution_id():
    observer = CaptureObserver()

    repository = CorrelationApprovalRepository()

    service = build_service(
        observer,
        repository,
    )

    base_request = operator_request()

    request = ToolRequest(
        arguments={},
        principal=(base_request.principal),
        session_id=(base_request.session_id),
        approval_id=None,
        context={
            "execution_id": ("client-controlled"),
            "trace_id": ("client-trace"),
        },
    )

    with pytest.raises(
        ToolApprovalRequiredError,
    ):
        service.run(
            "correlated-tool",
            request,
        )

    assert observer.events[-1].execution_id == repository.record.execution_id

    assert observer.events[-1].execution_id != "client-controlled"

    assert observer.events[-1].execution_id != "client-trace"


def test_public_models_expose_no_execution_context():
    for model in (
        AgentRunRequest,
        ChatRequest,
    ):
        fields = set(model.model_fields)

        assert "execution_context" not in fields

        assert "execution_id" not in fields
