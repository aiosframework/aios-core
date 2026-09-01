import pytest

from src.agents.base import (
    AgentRequest,
    AgentResult,
)
from src.agents.registry import (
    AgentRegistry,
    AgentRegistryError,
)


class FakeAgent:
    def __init__(
        self,
        name: str,
    ):
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        return AgentResult(
            response=f"handled: {request.message}"
        )


class InvalidAgent:
    name = "invalid"


def test_registry_starts_empty():
    registry = AgentRegistry()

    assert registry.count == 0
    assert registry.names() == []


def test_register_and_get_agent():
    registry = AgentRegistry()
    agent = FakeAgent("research")

    registry.register(agent)

    assert registry.count == 1
    assert registry.get("research") is agent


def test_agent_names_are_normalized():
    registry = AgentRegistry()
    agent = FakeAgent(" Research ")

    registry.register(agent)

    assert registry.names() == [
        "research"
    ]
    assert registry.get(
        "RESEARCH"
    ) is agent


def test_duplicate_agent_is_rejected():
    registry = AgentRegistry()

    registry.register(
        FakeAgent("research")
    )

    with pytest.raises(
        AgentRegistryError,
        match="agent already registered: research",
    ):
        registry.register(
            FakeAgent("RESEARCH")
        )


def test_unknown_agent_is_rejected():
    registry = AgentRegistry()

    with pytest.raises(
        AgentRegistryError,
        match="agent not registered: missing",
    ):
        registry.get("missing")


def test_empty_agent_name_is_rejected():
    registry = AgentRegistry()

    with pytest.raises(
        AgentRegistryError,
        match="agent name must not be empty",
    ):
        registry.register(
            FakeAgent("   ")
        )


def test_agent_without_run_is_rejected():
    registry = AgentRegistry()

    with pytest.raises(
        AgentRegistryError,
        match="must implement run",
    ):
        registry.register(
            InvalidAgent()
        )


def test_registered_agent_can_run():
    registry = AgentRegistry()

    registry.register(
        FakeAgent("echo")
    )

    result = registry.get(
        "echo"
    ).run(
        AgentRequest(
            message="hello",
            session_id="session-1",
        )
    )

    assert result == AgentResult(
        response="handled: hello"
    )
