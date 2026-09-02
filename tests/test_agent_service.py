import pytest

from src.agents.base import (
    AgentError,
    AgentRequest,
    AgentResult,
)
from src.agents.registry import AgentRegistry
from src.agents.service import (
    AgentExecutionError,
    AgentNotFoundError,
    AgentService,
)


class SuccessfulAgent:
    name = "research"

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        return AgentResult(
            response=f"researched: {request.message}",
            metadata={
                "session_id": request.session_id,
            },
        )


class FailingAgent:
    name = "failing"

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        raise AgentError(
            "agent execution failed."
        )


class InvalidResultAgent:
    name = "invalid-result"

    def run(
        self,
        request: AgentRequest,
    ):
        return "not-an-agent-result"


class BrokenAgent:
    name = "broken"

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        raise RuntimeError(
            "programming bug"
        )


def test_service_runs_registered_agent():
    registry = AgentRegistry()
    registry.register(
        SuccessfulAgent()
    )

    service = AgentService(registry)

    result = service.run(
        "research",
        AgentRequest(
            message="AIOS",
            session_id="session-1",
        ),
    )

    assert result == AgentResult(
        response="researched: AIOS",
        metadata={
            "session_id": "session-1",
        },
    )


def test_service_maps_unknown_agent():
    service = AgentService(
        AgentRegistry()
    )

    with pytest.raises(
        AgentNotFoundError,
        match="agent not registered: missing",
    ):
        service.run(
            "missing",
            AgentRequest(
                message="hello"
            ),
        )


def test_service_maps_declared_agent_failure():
    registry = AgentRegistry()
    registry.register(
        FailingAgent()
    )

    service = AgentService(registry)

    with pytest.raises(
        AgentExecutionError,
        match="agent execution failed",
    ):
        service.run(
            "failing",
            AgentRequest(
                message="hello"
            ),
        )


def test_service_rejects_invalid_agent_result():
    registry = AgentRegistry()
    registry.register(
        InvalidResultAgent()
    )

    service = AgentService(registry)

    with pytest.raises(
        AgentExecutionError,
        match="returned an invalid result",
    ):
        service.run(
            "invalid-result",
            AgentRequest(
                message="hello"
            ),
        )


def test_service_does_not_hide_programming_errors():
    registry = AgentRegistry()
    registry.register(
        BrokenAgent()
    )

    service = AgentService(registry)

    with pytest.raises(
        RuntimeError,
        match="programming bug",
    ):
        service.run(
            "broken",
            AgentRequest(
                message="hello"
            ),
        )


def test_service_preserves_agent_approval_required_signal():
    import pytest

    from src.agents.base import (
        AgentApprovalRequiredError,
        AgentRequest,
    )
    from src.agents.registry import AgentRegistry
    from src.agents.service import (
        AgentApprovalRequiredServiceError,
        AgentService,
    )

    class ApprovalAgent:
        name = "approval-agent"

        def run(
            self,
            request: AgentRequest,
        ):
            raise AgentApprovalRequiredError(
                "Tool execution requires approval."
            )

    registry = AgentRegistry()
    registry.register(
        ApprovalAgent()
    )

    service = AgentService(
        registry
    )

    with pytest.raises(
        AgentApprovalRequiredServiceError,
        match="requires approval",
    ) as exc_info:
        service.run(
            "approval-agent",
            AgentRequest(
                message="calculate",
            ),
        )

    assert isinstance(
        exc_info.value.__cause__,
        AgentApprovalRequiredError,
    )

def test_service_preserves_agent_authorization_signal():
    import pytest

    from src.agents.base import (
        AgentAuthorizationError,
        AgentRequest,
    )
    from src.agents.registry import AgentRegistry
    from src.agents.service import (
        AgentAuthorizationServiceError,
        AgentService,
    )

    class UnauthorizedAgent:
        name = "unauthorized-agent"

        def run(
            self,
            request: AgentRequest,
        ):
            raise AgentAuthorizationError(
                "Tool execution is not authorized."
            )

    registry = AgentRegistry()
    registry.register(
        UnauthorizedAgent()
    )

    service = AgentService(
        registry
    )

    with pytest.raises(
        AgentAuthorizationServiceError,
        match="not authorized",
    ) as exc_info:
        service.run(
            "unauthorized-agent",
            AgentRequest(
                message="calculate",
            ),
        )

    assert isinstance(
        exc_info.value.__cause__,
        AgentAuthorizationError,
    )
