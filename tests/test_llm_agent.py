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


class FakeConversationService:
    def __init__(
        self,
        history=None,
        load_error=None,
        persist_error=None,
    ):
        self.history = list(
            history or []
        )
        self.load_error = load_error
        self.persist_error = persist_error
        self.load_calls = []
        self.persist_calls = []

    def load_history(
        self,
        session_id: str,
    ):
        self.load_calls.append(
            session_id
        )

        if self.load_error is not None:
            raise self.load_error

        return list(self.history)

    def persist_turn(
        self,
        session_id: str,
        profile: str,
        user_content: str,
        assistant_content: str,
        history,
    ):
        self.persist_calls.append(
            {
                "session_id": session_id,
                "profile": profile,
                "user_content": user_content,
                "assistant_content": assistant_content,
                "history": list(history),
            }
        )

        if self.persist_error is not None:
            raise self.persist_error


def test_llm_agent_uses_session_history():
    from src.memory.base import MemoryMessage

    history = [
        MemoryMessage(
            role="user",
            content="previous question",
        ),
        MemoryMessage(
            role="assistant",
            content="previous answer",
        ),
    ]

    conversation = FakeConversationService(
        history=history
    )
    gateway = FakeGateway()

    agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
        conversation_service=conversation,
    )

    agent.run(
        AgentRequest(
            message="new question",
            session_id="session-1",
        )
    )

    assert conversation.load_calls == [
        "session-1"
    ]

    assert gateway.calls == [
        (
            [
                {
                    "role": "user",
                    "content": "previous question",
                },
                {
                    "role": "assistant",
                    "content": "previous answer",
                },
                {
                    "role": "user",
                    "content": "new question",
                },
            ],
            "aios-free",
        )
    ]


def test_llm_agent_persists_session_turn():
    conversation = FakeConversationService()
    gateway = FakeGateway()

    agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
        conversation_service=conversation,
    )

    agent.run(
        AgentRequest(
            message="hello",
            session_id="session-1",
        )
    )

    assert conversation.persist_calls == [
        {
            "session_id": "session-1",
            "profile": "free",
            "user_content": "hello",
            "assistant_content": "model response",
            "history": [],
        }
    ]


def test_llm_agent_without_session_remains_stateless():
    conversation = FakeConversationService()
    gateway = FakeGateway()

    agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
        conversation_service=conversation,
    )

    agent.run(
        AgentRequest(
            message="hello"
        )
    )

    assert conversation.load_calls == []
    assert conversation.persist_calls == []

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


def test_llm_agent_maps_history_failure():
    from src.sessions.conversation_service import (
        ConversationServiceError,
    )

    conversation = FakeConversationService(
        load_error=ConversationServiceError(
            "conversation history unavailable"
        )
    )
    gateway = FakeGateway()

    agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
        conversation_service=conversation,
    )

    with pytest.raises(
        AgentError,
        match="conversation history unavailable",
    ):
        agent.run(
            AgentRequest(
                message="hello",
                session_id="session-1",
            )
        )

    assert gateway.calls == []


def test_llm_agent_maps_persistence_failure():
    from src.sessions.conversation_service import (
        ConversationServiceError,
    )

    conversation = FakeConversationService(
        persist_error=ConversationServiceError(
            "conversation persistence unavailable"
        )
    )

    agent = LLMAgent(
        name="assistant",
        gateway=FakeGateway(),
        router=FakeRouter(),
        conversation_service=conversation,
    )

    with pytest.raises(
        AgentError,
        match="conversation persistence unavailable",
    ):
        agent.run(
            AgentRequest(
                message="hello",
                session_id="session-1",
            )
        )
