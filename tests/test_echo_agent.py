from src.agents.base import (
    AgentRequest,
    AgentResult,
)
from src.agents.echo import EchoAgent


def test_echo_agent_returns_message():
    agent = EchoAgent()

    result = agent.run(
        AgentRequest(
            message="hello",
            session_id="session-1",
        )
    )

    assert result == AgentResult(
        response="hello",
        metadata={
            "agent": "echo",
        },
    )
