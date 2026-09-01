import pytest

from src.agents.base import (
    AgentError,
    AgentRequest,
    AgentResult,
)
from src.agents.langgraph import LangGraphAgent


class SuccessfulAgent:
    name = "inner"

    def __init__(self):
        self.requests = []

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        self.requests.append(request)

        return AgentResult(
            response=f"handled: {request.message}",
            metadata={
                "inner_agent": self.name,
            },
        )


class FailingAgent:
    name = "failing"

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        raise AgentError(
            "inner agent failed"
        )


class InvalidAgent:
    name = "invalid"

    def run(
        self,
        request: AgentRequest,
    ):
        return "invalid-result"


def test_langgraph_agent_runs_inner_agent():
    inner = SuccessfulAgent()

    agent = LangGraphAgent(
        name="assistant",
        agent=inner,
    )

    request = AgentRequest(
        message="hello",
        session_id="session-1",
        context={
            "source": "test",
        },
    )

    result = agent.run(request)

    assert agent.name == "assistant"

    assert inner.requests == [
        request
    ]

    assert result == AgentResult(
        response="handled: hello",
        metadata={
            "inner_agent": "inner",
        },
    )


def test_langgraph_agent_propagates_agent_error():
    agent = LangGraphAgent(
        name="assistant",
        agent=FailingAgent(),
    )

    with pytest.raises(
        AgentError,
        match="inner agent failed",
    ):
        agent.run(
            AgentRequest(
                message="hello"
            )
        )


def test_langgraph_agent_rejects_invalid_result():
    agent = LangGraphAgent(
        name="assistant",
        agent=InvalidAgent(),
    )

    with pytest.raises(
        AgentError,
        match="returned an invalid result",
    ):
        agent.run(
            AgentRequest(
                message="hello"
            )
        )
