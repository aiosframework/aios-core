import pytest

import src.core.engine as engine_module
from src.agents.base import (
    AgentRequest,
    AgentResult,
)
from src.agents.service import (
    AgentExecutionError,
    AgentNotFoundError,
)
from src.core.engine import (
    AIEngine,
    AIEngineError,
    AIEngineInputError,
)


class FakeAgentRegistry:
    count = 3


class ReadyGateway:
    def is_ready(self):
        return True


class FakeAgentService:
    def __init__(
        self,
        result=None,
        error=None,
    ):
        self.result = (
            result
            or AgentResult(
                response="agent response"
            )
        )
        self.error = error
        self.calls = []

    def run(
        self,
        name: str,
        request: AgentRequest,
    ) -> AgentResult:
        self.calls.append(
            (name, request)
        )

        if self.error is not None:
            raise self.error

        return self.result


def test_health_reports_registered_agent_count(
    monkeypatch,
):
    monkeypatch.setattr(
        engine_module,
        "agent_registry",
        FakeAgentRegistry(),
    )

    monkeypatch.setattr(
        engine_module,
        "llm_gateway",
        ReadyGateway(),
    )

    engine = AIEngine()

    monkeypatch.setattr(
        engine,
        "_postgres_ready",
        lambda: True,
    )
    monkeypatch.setattr(
        engine,
        "_redis_ready",
        lambda: True,
    )
    monkeypatch.setattr(
        engine,
        "_qdrant_ready",
        lambda: True,
    )

    result = engine.health()

    assert result["agents"] == 3


def test_run_agent_delegates_to_agent_service(
    monkeypatch,
):
    service = FakeAgentService(
        result=AgentResult(
            response="done",
            metadata={
                "kind": "test",
            },
        )
    )

    monkeypatch.setattr(
        engine_module,
        "_build_agent_service",
        lambda: service,
    )

    result = AIEngine().run_agent(
        " Research ",
        "find this",
        session_id="session-1",
        context={
            "source": "test",
        },
    )

    assert result == {
        "response": "done",
        "metadata": {
            "kind": "test",
        },
    }

    assert service.calls == [
        (
            "Research",
            AgentRequest(
                message="find this",
                session_id="session-1",
                context={
                    "source": "test",
                },
            ),
        )
    ]


def test_run_agent_maps_unknown_agent_to_input_error(
    monkeypatch,
):
    service = FakeAgentService(
        error=AgentNotFoundError(
            "agent not registered: missing"
        )
    )

    monkeypatch.setattr(
        engine_module,
        "_build_agent_service",
        lambda: service,
    )

    with pytest.raises(
        AIEngineInputError,
        match="agent not registered: missing",
    ):
        AIEngine().run_agent(
            "missing",
            "hello",
        )


def test_run_agent_maps_execution_failure(
    monkeypatch,
):
    service = FakeAgentService(
        error=AgentExecutionError(
            "agent execution failed"
        )
    )

    monkeypatch.setattr(
        engine_module,
        "_build_agent_service",
        lambda: service,
    )

    with pytest.raises(
        AIEngineError,
        match="agent execution failed",
    ):
        AIEngine().run_agent(
            "failing",
            "hello",
        )


def test_run_agent_rejects_empty_agent_name():
    with pytest.raises(
        AIEngineInputError,
        match="agent_name must not be empty",
    ):
        AIEngine().run_agent(
            "   ",
            "hello",
        )


def test_engine_preserves_agent_approval_required_signal(
    monkeypatch,
):
    import pytest

    import src.core.engine as engine_module
    from src.agents.service import (
        AgentApprovalRequiredServiceError,
    )
    from src.core.engine import (
        AIEngineApprovalRequiredError,
    )

    class ApprovalAgentService:
        def run(
            self,
            name,
            request,
        ):
            raise AgentApprovalRequiredServiceError(
                "Tool execution requires approval."
            )

    monkeypatch.setattr(
        engine_module,
        "_build_agent_service",
        lambda: ApprovalAgentService(),
    )

    with pytest.raises(
        AIEngineApprovalRequiredError,
        match="requires approval",
    ) as exc_info:
        engine_module.engine.run_agent(
            "assistant",
            "calculate",
        )

    assert isinstance(
        exc_info.value.__cause__,
        AgentApprovalRequiredServiceError,
    )

def test_engine_preserves_agent_authorization_signal(
    monkeypatch,
):
    import pytest

    import src.core.engine as engine_module
    from src.agents.service import (
        AgentAuthorizationServiceError,
    )
    from src.core.engine import (
        AIEngineAuthorizationError,
    )

    class UnauthorizedAgentService:
        def run(
            self,
            name,
            request,
        ):
            raise AgentAuthorizationServiceError(
                "Tool execution is not authorized."
            )

    monkeypatch.setattr(
        engine_module,
        "_build_agent_service",
        lambda: UnauthorizedAgentService(),
    )

    with pytest.raises(
        AIEngineAuthorizationError,
        match="not authorized",
    ) as exc_info:
        engine_module.engine.run_agent(
            "assistant",
            "calculate",
        )

    assert isinstance(
        exc_info.value.__cause__,
        AgentAuthorizationServiceError,
    )
