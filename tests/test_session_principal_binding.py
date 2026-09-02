from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from src.agents.base import AgentRequest
from src.agents.llm import LLMAgent
from src.api.dependencies import authenticated_principal
from src.api.main import app
from src.core.engine import engine
from src.memory.base import MemoryMessage
from src.security.base import Principal
from src.sessions.base import SessionMetadata
from src.sessions.conversation import StoredMessage
from src.sessions.conversation_service import (
    ConversationOwnershipError,
    ConversationService,
)

OWNER_A = "principal-owner-a"
OWNER_B = "principal-owner-b"

PRINCIPAL = Principal(
    subject=OWNER_A,
    roles=frozenset({"operator"}),
)


def metadata(
    owner_subject=OWNER_A,
):
    now = datetime.now(UTC)

    return SessionMetadata(
        session_id="session-1",
        profile="free",
        message_count=2,
        created_at=now,
        updated_at=now,
        owner_subject=owner_subject,
    )


class RecordingMemoryStore:
    def __init__(self, events):
        self.events = events
        self.get_calls = []
        self.replace_calls = []
        self.clear_calls = []

    def get_messages(
        self,
        session_id,
        limit=20,
    ):
        self.events.append(("memory-get", session_id))
        self.get_calls.append((session_id, limit))
        return []

    def replace_messages(
        self,
        session_id,
        messages,
    ):
        self.events.append(("memory-replace", session_id))
        self.replace_calls.append(
            (
                session_id,
                list(messages),
            )
        )

    def clear(self, session_id):
        self.events.append(("memory-clear", session_id))
        self.clear_calls.append(session_id)


class RecordingSessionRepository:
    def __init__(
        self,
        events,
        *,
        exists=True,
        owner_subject=OWNER_A,
    ):
        self.events = events
        self.exists = exists
        self.owner_subject = owner_subject
        self.delete_calls = []

    def get(
        self,
        session_id,
        owner_subject=None,
    ):
        self.events.append(
            (
                "session-get",
                session_id,
                owner_subject,
            )
        )

        if not self.exists:
            return None

        if owner_subject is None:
            return metadata(self.owner_subject)

        if self.owner_subject == owner_subject:
            return metadata(self.owner_subject)

        return None

    def delete(
        self,
        session_id,
        owner_subject=None,
    ):
        self.delete_calls.append(
            (
                session_id,
                owner_subject,
            )
        )

        if not self.exists:
            return False

        return owner_subject is None or owner_subject == self.owner_subject


class RecordingConversationRepository:
    def __init__(
        self,
        events,
        *,
        owner_subject=OWNER_A,
    ):
        self.events = events
        self.owner_subject = owner_subject
        self.get_calls = []
        self.persist_calls = []

    def get_messages(
        self,
        session_id,
        limit=20,
        owner_subject=None,
    ):
        self.events.append(
            (
                "conversation-get",
                session_id,
                owner_subject,
            )
        )

        self.get_calls.append(
            (
                session_id,
                limit,
                owner_subject,
            )
        )

        now = datetime.now(UTC)

        return [
            StoredMessage(
                id=1,
                session_id=session_id,
                role="user",
                content="persistent",
                created_at=now,
            )
        ]

    def persist_turn(
        self,
        session_id,
        profile,
        user_content,
        assistant_content,
        owner_subject=None,
    ):
        self.persist_calls.append(
            {
                "session_id": session_id,
                "profile": profile,
                "user_content": user_content,
                "assistant_content": (assistant_content),
                "owner_subject": (owner_subject),
            }
        )

        return metadata(owner_subject)


def build_service(
    *,
    exists=True,
    owner_subject=OWNER_A,
):
    events = []

    memory = RecordingMemoryStore(events)

    sessions = RecordingSessionRepository(
        events,
        exists=exists,
        owner_subject=owner_subject,
    )

    conversations = RecordingConversationRepository(
        events,
        owner_subject=owner_subject,
    )

    service = ConversationService(
        memory_store=memory,
        conversation_repository=(conversations),
        session_repository=sessions,
        max_messages=20,
    )

    return (
        service,
        memory,
        sessions,
        conversations,
        events,
    )


def test_owned_history_checks_postgres_before_cache():
    (
        service,
        memory,
        _,
        conversations,
        events,
    ) = build_service()

    result = service.load_history(
        "session-1",
        owner_subject=OWNER_A,
    )

    assert result == [
        MemoryMessage(
            role="user",
            content="persistent",
        )
    ]

    assert events[0] == (
        "session-get",
        "session-1",
        OWNER_A,
    )

    assert memory.get_calls

    cache_session_id = memory.get_calls[0][0]

    assert cache_session_id != "session-1"

    assert conversations.get_calls == [
        (
            "session-1",
            20,
            OWNER_A,
        )
    ]

    assert memory.replace_calls[0][0] == cache_session_id


def test_absent_session_does_not_read_stale_cache():
    (
        service,
        memory,
        _,
        conversations,
        _,
    ) = build_service(exists=False)

    assert (
        service.load_history(
            "session-1",
            owner_subject=OWNER_A,
        )
        == []
    )

    assert memory.get_calls == []
    assert conversations.get_calls == []


def test_foreign_session_denied_before_cache_read():
    (
        service,
        memory,
        _,
        conversations,
        _,
    ) = build_service(owner_subject=OWNER_B)

    with pytest.raises(
        ConversationOwnershipError,
        match="not authorized",
    ):
        service.load_history(
            "session-1",
            owner_subject=OWNER_A,
        )

    assert memory.get_calls == []
    assert conversations.get_calls == []


def test_persist_turn_forwards_owner_and_scopes_cache():
    (
        service,
        memory,
        _,
        conversations,
        _,
    ) = build_service()

    service.persist_turn(
        session_id="session-1",
        profile="free",
        user_content="hello",
        assistant_content="world",
        history=[],
        owner_subject=OWNER_A,
    )

    assert conversations.persist_calls[0]["owner_subject"] == OWNER_A

    assert memory.replace_calls[0][0] != "session-1"


class FakeRouter:
    def select(self, profile):
        return f"model-{profile}"


class AgentConversationService:
    def __init__(self):
        self.load_calls = []
        self.persist_calls = []

    def load_history(
        self,
        session_id,
        owner_subject=None,
    ):
        self.load_calls.append(
            (
                session_id,
                owner_subject,
            )
        )
        return []

    def persist_turn(
        self,
        session_id,
        profile,
        user_content,
        assistant_content,
        history,
        owner_subject=None,
    ):
        self.persist_calls.append(
            (
                session_id,
                owner_subject,
            )
        )


def test_llm_agent_binds_principal_to_session_service():
    conversation = AgentConversationService()

    agent = LLMAgent(
        name="assistant",
        gateway=object(),
        router=FakeRouter(),
        profile="free",
        conversation_service=(conversation),
    )

    request = AgentRequest(
        message="hello",
        session_id="session-1",
        principal=PRINCIPAL,
    )

    context = agent.prepare(request)

    agent.finalize(
        context,
        "done",
    )

    assert conversation.load_calls == [
        (
            "session-1",
            OWNER_A,
        )
    ]

    assert conversation.persist_calls == [
        (
            "session-1",
            OWNER_A,
        )
    ]


@pytest.fixture
def authenticated_client():
    app.dependency_overrides[authenticated_principal] = lambda: PRINCIPAL

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(
            authenticated_principal,
            None,
        )


def test_chat_api_passes_authenticated_principal(
    monkeypatch,
    authenticated_client,
):
    captured = {}

    def fake_chat(
        message,
        profile="free",
        session_id=None,
        principal=None,
    ):
        captured["principal"] = principal

        return {
            "session_id": (session_id or "generated-session"),
            "model": "aios-free",
            "response": "ok",
        }

    monkeypatch.setattr(
        engine,
        "chat",
        fake_chat,
    )

    response = authenticated_client.post(
        "/chat",
        json={
            "message": "hello",
            "session_id": "session-1",
        },
    )

    assert response.status_code == 200
    assert captured["principal"] == PRINCIPAL


def test_session_routes_pass_authenticated_principal(
    monkeypatch,
    authenticated_client,
):
    captured = {
        "get": None,
        "clear": None,
    }

    def fake_get(
        session_id,
        principal=None,
    ):
        captured["get"] = principal
        return []

    def fake_clear(
        session_id,
        principal=None,
    ):
        captured["clear"] = principal

    monkeypatch.setattr(
        engine,
        "get_session_messages",
        fake_get,
    )

    monkeypatch.setattr(
        engine,
        "clear_session",
        fake_clear,
    )

    get_response = authenticated_client.get("/sessions/session-1/messages")

    delete_response = authenticated_client.delete("/sessions/session-1")

    assert get_response.status_code == 200
    assert delete_response.status_code == 200

    assert captured["get"] == PRINCIPAL

    assert captured["clear"] == PRINCIPAL


def test_conversation_service_fails_closed_without_owner():
    (
        service,
        memory,
        _,
        conversations,
        _,
    ) = build_service()

    with pytest.raises(
        ConversationOwnershipError,
        match="owner is required",
    ):
        service.load_history("session-1")

    assert memory.get_calls == []
    assert conversations.get_calls == []


def test_engine_session_operations_fail_closed_without_principal():
    from src.core.engine import (
        AIEngine,
        AIEngineAuthorizationError,
    )

    instance = AIEngine()

    with pytest.raises(
        AIEngineAuthorizationError,
        match="Authenticated principal",
    ):
        instance.chat("hello")

    with pytest.raises(
        AIEngineAuthorizationError,
        match="Authenticated principal",
    ):
        instance.get_session_messages("session-1")

    with pytest.raises(
        AIEngineAuthorizationError,
        match="Authenticated principal",
    ):
        instance.clear_session("session-1")

    with pytest.raises(
        AIEngineAuthorizationError,
        match="Authenticated principal",
    ):
        instance.run_agent(
            "echo",
            "hello",
            session_id="session-1",
        )


def test_llm_agent_session_fails_closed_without_principal():
    from src.agents.base import AgentError

    conversation = AgentConversationService()

    agent = LLMAgent(
        name="assistant",
        gateway=object(),
        router=FakeRouter(),
        profile="free",
        conversation_service=conversation,
    )

    with pytest.raises(
        AgentError,
        match="Authenticated principal",
    ):
        agent.prepare(
            AgentRequest(
                message="hello",
                session_id="session-1",
            )
        )

    assert conversation.load_calls == []
