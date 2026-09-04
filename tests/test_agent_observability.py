from uuid import uuid4

import pytest

import src.agents.observability as observability_module
from src.agents.base import (
    AgentApprovalRequiredError,
    AgentRequest,
    AgentResult,
)
from src.agents.observability import (
    AgentExecutionEvent,
    LoggingAgentExecutionObserver,
)
from src.agents.service import (
    AgentApprovalRequiredServiceError,
    AgentService,
)
from src.core.execution import (
    ExecutionContext,
)


class FakeRegistry:
    def __init__(
        self,
        agent,
    ):
        self.agent = agent

    def get(
        self,
        name,
    ):
        return self.agent


class CaptureObserver:
    def __init__(
        self,
    ):
        self.events = []

    def record(
        self,
        event,
    ):
        self.events.append(event)


class SuccessfulAgent:
    def run(
        self,
        request,
    ):
        return AgentResult(
            response="ok",
            metadata={
                "agent": "safe-agent",
            },
        )


class ApprovalAgent:
    def __init__(
        self,
        execution_id,
    ):
        self.execution_id = execution_id

    def run(
        self,
        request,
    ):
        request.execution_context.adopt_persisted(self.execution_id)

        raise AgentApprovalRequiredError(
            "approval required",
            approval_id=str(uuid4()),
        )


def request_with_context(
    execution_context=None,
):
    return AgentRequest(
        message="synthetic-message",
        session_id=("synthetic-session"),
        principal=None,
        approval_id=None,
        context={
            "execution_id": ("untrusted-value"),
        },
        execution_context=(execution_context or ExecutionContext()),
    )


def test_agent_success_event_uses_trusted_execution_id():
    observer = CaptureObserver()

    service = AgentService(
        FakeRegistry(SuccessfulAgent()),
        observer=observer,
    )

    request = request_with_context()

    result = service.run(
        "safe-agent",
        request,
    )

    assert result.response == "ok"

    assert len(observer.events) == 1

    event = observer.events[0]

    assert event.execution_id == request.execution_context.execution_id

    assert event.outcome == "succeeded"

    assert event.agent_name == "safe-agent"

    assert event.session_present is True


def test_agent_approval_event_uses_persisted_execution_id():
    persisted = str(uuid4())

    observer = CaptureObserver()

    request = request_with_context()

    initial = request.execution_context.execution_id

    service = AgentService(
        FakeRegistry(ApprovalAgent(persisted)),
        observer=observer,
    )

    with pytest.raises(AgentApprovalRequiredServiceError):
        service.run(
            "safe-agent",
            request,
        )

    assert persisted != initial

    assert request.execution_context.execution_id == persisted

    event = observer.events[-1]

    assert event.execution_id == persisted

    assert event.outcome == "approval_required"


def test_agent_event_contains_safe_metadata_only():
    fields = set(AgentExecutionEvent.__dataclass_fields__)

    assert fields == {
        "execution_id",
        "agent_name",
        "duration_ms",
        "outcome",
        "error_type",
        "session_present",
    }

    for forbidden in (
        "message",
        "prompt",
        "response",
        "arguments",
        "context",
        "principal",
        "approval_id",
        "session_id",
        "headers",
        "credentials",
        "token",
        "url",
        "path",
    ):
        assert forbidden not in fields


def test_logging_agent_observer_keeps_execution_id_structured(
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

    event = AgentExecutionEvent(
        execution_id=execution_id,
        agent_name="safe-agent",
        duration_ms=1.0,
        outcome="succeeded",
        error_type=None,
        session_present=False,
    )

    LoggingAgentExecutionObserver().record(event)

    assert captured["kwargs"]["extra"] == {"execution_id": (execution_id)}

    assert execution_id not in captured["message"]

    assert all(execution_id not in str(value) for value in captured["args"])


def test_agent_observer_failure_is_fail_safe_and_sanitized(
    caplog,
):
    secret = "synthetic-agent-observer-secret"

    class FailingObserver:
        @staticmethod
        def record(
            event,
        ):
            raise RuntimeError(secret)

    service = AgentService(
        FakeRegistry(SuccessfulAgent()),
        observer=FailingObserver(),
    )

    result = service.run(
        "safe-agent",
        request_with_context(),
    )

    assert result.response == "ok"

    assert secret not in (caplog.text)

    assert "Agent execution observer failed." in caplog.text
