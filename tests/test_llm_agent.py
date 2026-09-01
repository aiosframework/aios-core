import pytest

from src.agents.base import (
    AgentError,
    AgentRequest,
    AgentResult,
)
from src.agents.llm import LLMAgent
from src.llm.gateway import LLMGatewayError
from src.llm.router import ModelRoutingError


class FakeRouter:
    def __init__(
        self,
        model: str = "aios-free",
        error=None,
    ):
        self.model = model
        self.error = error
        self.profiles = []

    def select(
        self,
        profile: str,
    ) -> str:
        self.profiles.append(profile)

        if self.error is not None:
            raise self.error

        return self.model


class FakeGateway:
    def __init__(
        self,
        error=None,
    ):
        self.error = error
        self.calls = []

    def chat(
        self,
        messages,
        model=None,
    ):
        self.calls.append(
            (messages, model)
        )

        if self.error is not None:
            raise self.error

        return {
            "model": model,
            "response": "model response",
        }


def test_llm_agent_routes_and_calls_gateway():
    router = FakeRouter()
    gateway = FakeGateway()

    agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=router,
        profile="free",
    )

    result = agent.run(
        AgentRequest(
            message="hello",
            session_id="session-1",
        )
    )

    assert router.profiles == [
        "free"
    ]

    assert gateway.calls == [
        (
            [
                {
                    "role": "user",
                    "content": "hello",
                }
            ],
            "aios-free",
        )
    ]

    assert result == AgentResult(
        response="model response",
        metadata={
            "agent": "assistant",
            "profile": "free",
            "model": "aios-free",
        },
    )


def test_llm_agent_uses_configured_profile():
    router = FakeRouter(
        model="aios-default"
    )
    gateway = FakeGateway()

    agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=router,
        profile="default",
    )

    agent.run(
        AgentRequest(
            message="hello"
        )
    )

    assert router.profiles == [
        "default"
    ]

    assert gateway.calls[0][1] == (
        "aios-default"
    )


def test_llm_agent_maps_routing_failure():
    router = FakeRouter(
        error=ModelRoutingError(
            "Unknown model profile: missing"
        )
    )

    agent = LLMAgent(
        name="assistant",
        gateway=FakeGateway(),
        router=router,
        profile="missing",
    )

    with pytest.raises(
        AgentError,
        match="Unknown model profile: missing",
    ):
        agent.run(
            AgentRequest(
                message="hello"
            )
        )


def test_llm_agent_maps_gateway_failure():
    gateway = FakeGateway(
        error=LLMGatewayError(
            "LiteLLM gateway is unreachable."
        )
    )

    agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
    )

    with pytest.raises(
        AgentError,
        match="LiteLLM gateway is unreachable",
    ):
        agent.run(
            AgentRequest(
                message="hello"
            )
        )
