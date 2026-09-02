import pytest

import src.core.engine as engine_module
from src.core.engine import AIEngine
from src.memory.base import MemoryMessage
from src.security.base import Principal
from src.sessions.base import SessionRepositoryError

TEST_PRINCIPAL = Principal(
    subject="test-operator",
    roles=frozenset({"operator"}),
)


class FakeConversationRepository:
    def __init__(self):
        self.history: dict[str, list[MemoryMessage]] = {}
        self.persisted = []

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
        owner_subject=None,
    ):
        return self.history.get(
            session_id,
            [],
        )[-limit:]

    def persist_turn(
        self,
        session_id: str,
        profile: str,
        user_content: str,
        assistant_content: str,
        owner_subject=None,
    ):
        self.persisted.append(
            (
                session_id,
                profile,
                user_content,
                assistant_content,
            )
        )

        self.history.setdefault(
            session_id,
            [],
        ).extend(
            [
                MemoryMessage(
                    role="user",
                    content=user_content,
                ),
                MemoryMessage(
                    role="assistant",
                    content=assistant_content,
                ),
            ]
        )


class FakeSessionRepository:
    def __init__(
        self,
        conversation_repository,
    ):
        self.conversation_repository = conversation_repository
        self.deleted = []

    def delete(
        self,
        session_id: str,
        owner_subject=None,
    ):
        self.deleted.append(session_id)

        self.conversation_repository.history.pop(
            session_id,
            None,
        )

        return True

    def get(
        self,
        session_id,
        owner_subject=None,
    ):
        if getattr(self, "fail", False):
            raise SessionRepositoryError("PostgreSQL session repository operation failed.")

        return object()


@pytest.fixture(autouse=True)
def isolate_persistent_repositories(
    monkeypatch,
):
    conversation_repository = FakeConversationRepository()

    session_repository = FakeSessionRepository(conversation_repository)

    monkeypatch.setattr(
        engine_module,
        "conversation_repository",
        conversation_repository,
    )

    monkeypatch.setattr(
        engine_module,
        "session_repository",
        session_repository,
    )

    return conversation_repository


class FakeMemoryStore:
    def __init__(self):
        self.messages: dict[str, list[MemoryMessage]] = {}

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
    ):
        session_id = self._canonical_session_id(session_id)
        return self.messages.get(session_id, [])[-limit:]

    def append_message(
        self,
        session_id: str,
        message: MemoryMessage,
    ):
        session_id = self._canonical_session_id(session_id)
        self.messages.setdefault(session_id, []).append(message)

    def replace_messages(
        self,
        session_id: str,
        messages: list[MemoryMessage],
    ):
        session_id = self._canonical_session_id(session_id)
        self.messages[session_id] = list(messages)

    def clear(self, session_id: str):
        session_id = self._canonical_session_id(session_id)
        self.messages.pop(session_id, None)

    @staticmethod
    def _canonical_session_id(
        session_id,
    ):
        if not isinstance(session_id, str):
            return session_id

        prefix, separator, remainder = session_id.partition(":")

        if (
            separator
            and len(prefix) == 64
            and all(char in "0123456789abcdef" for char in prefix.lower())
        ):
            return remainder

        return session_id


class FakeRouter:
    def select(self, profile: str):
        return f"model-{profile}"


class FakeGateway:
    def __init__(self):
        self.last_messages = None
        self.last_model = None

    def chat(self, messages, model=None):
        self.last_messages = messages
        self.last_model = model

        return {
            "model": model,
            "response": "assistant reply",
        }


def test_chat_persists_conversation(monkeypatch):
    memory = FakeMemoryStore()
    gateway = FakeGateway()

    monkeypatch.setattr(engine_module, "memory_store", memory)
    monkeypatch.setattr(engine_module, "model_router", FakeRouter())
    monkeypatch.setattr(engine_module, "llm_gateway", gateway)

    engine = AIEngine()

    result = engine.chat(
        "hello",
        profile="free",
        session_id="session-1",
        principal=TEST_PRINCIPAL,
    )

    assert result == {
        "session_id": "session-1",
        "model": "model-free",
        "response": "assistant reply",
    }

    assert memory.messages["session-1"] == [
        MemoryMessage(role="user", content="hello"),
        MemoryMessage(
            role="assistant",
            content="assistant reply",
        ),
    ]


def test_chat_sends_previous_history(
    monkeypatch,
    isolate_persistent_repositories,
):
    memory = FakeMemoryStore()
    gateway = FakeGateway()

    memory.messages["session-1"] = [
        MemoryMessage(
            role="user",
            content="My name is Ada",
        ),
        MemoryMessage(
            role="assistant",
            content="Nice to meet you",
        ),
    ]

    isolate_persistent_repositories.history["session-1"] = list(memory.messages["session-1"])

    monkeypatch.setattr(engine_module, "memory_store", memory)
    monkeypatch.setattr(engine_module, "model_router", FakeRouter())
    monkeypatch.setattr(engine_module, "llm_gateway", gateway)

    engine = AIEngine()

    engine.chat(
        "What is my name?",
        session_id="session-1",
        principal=TEST_PRINCIPAL,
    )

    assert gateway.last_messages == [
        {
            "role": "user",
            "content": "My name is Ada",
        },
        {
            "role": "assistant",
            "content": "Nice to meet you",
        },
        {
            "role": "user",
            "content": "What is my name?",
        },
    ]


def test_chat_generates_session_id(monkeypatch):
    memory = FakeMemoryStore()
    gateway = FakeGateway()

    monkeypatch.setattr(engine_module, "memory_store", memory)
    monkeypatch.setattr(engine_module, "model_router", FakeRouter())
    monkeypatch.setattr(engine_module, "llm_gateway", gateway)

    result = AIEngine().chat("hello", principal=TEST_PRINCIPAL)

    assert result["session_id"]


def test_get_session_messages(
    monkeypatch,
    isolate_persistent_repositories,
):
    memory = FakeMemoryStore()
    memory.messages["session-1"] = [
        MemoryMessage(role="user", content="hello"),
        MemoryMessage(role="assistant", content="hi"),
    ]

    isolate_persistent_repositories.history["session-1"] = list(memory.messages["session-1"])

    monkeypatch.setattr(engine_module, "memory_store", memory)

    result = AIEngine().get_session_messages("session-1", principal=TEST_PRINCIPAL)

    assert result == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]


def test_clear_session(monkeypatch):
    memory = FakeMemoryStore()
    memory.messages["session-1"] = [
        MemoryMessage(role="user", content="hello"),
    ]

    monkeypatch.setattr(engine_module, "memory_store", memory)

    engine = AIEngine()
    engine.clear_session("session-1", principal=TEST_PRINCIPAL)

    assert engine.get_session_messages("session-1", principal=TEST_PRINCIPAL) == []
