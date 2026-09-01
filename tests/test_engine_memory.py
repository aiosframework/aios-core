import src.core.engine as engine_module
from src.core.engine import AIEngine
from src.memory.base import MemoryMessage


class FakeMemoryStore:
    def __init__(self):
        self.messages: dict[str, list[MemoryMessage]] = {}

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
    ):
        return self.messages.get(session_id, [])[-limit:]

    def append_message(
        self,
        session_id: str,
        message: MemoryMessage,
    ):
        self.messages.setdefault(session_id, []).append(message)

    def clear(self, session_id: str):
        self.messages.pop(session_id, None)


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


def test_chat_sends_previous_history(monkeypatch):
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

    monkeypatch.setattr(engine_module, "memory_store", memory)
    monkeypatch.setattr(engine_module, "model_router", FakeRouter())
    monkeypatch.setattr(engine_module, "llm_gateway", gateway)

    engine = AIEngine()

    engine.chat(
        "What is my name?",
        session_id="session-1",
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

    result = AIEngine().chat("hello")

    assert result["session_id"]


def test_get_session_messages(monkeypatch):
    memory = FakeMemoryStore()
    memory.messages["session-1"] = [
        MemoryMessage(role="user", content="hello"),
        MemoryMessage(role="assistant", content="hi"),
    ]

    monkeypatch.setattr(engine_module, "memory_store", memory)

    result = AIEngine().get_session_messages("session-1")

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
    engine.clear_session("session-1")

    assert engine.get_session_messages("session-1") == []
