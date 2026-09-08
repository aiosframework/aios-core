from types import SimpleNamespace

import pytest

import src.core.engine as engine_module
from src.core.engine import (
    AIEngine,
    AIEngineDependencyError,
)
from src.retrieval.service import (
    ChatRAGError,
    ChatRAGResult,
    ChatRAGSource,
)
from src.security.base import Principal

PRINCIPAL = Principal(
    subject="operator-1",
    roles=frozenset({"operator"}),
)


class FakeRouter:
    def select(self, profile):
        return f"model-{profile}"


class FakeGateway:
    def __init__(self):
        self.calls = []

    def chat(self, messages, model=None):
        self.calls.append(
            {
                "messages": list(messages),
                "model": model,
            }
        )
        return {
            "model": model,
            "response": "assistant response",
        }


class FakeConversationService:
    def __init__(self, history=()):
        self.history = list(history)
        self.loads = []
        self.persisted = []

    def load_history(
        self,
        session_id,
        *,
        owner_subject,
    ):
        self.loads.append(
            {
                "session_id": session_id,
                "owner_subject": owner_subject,
            }
        )
        return list(self.history)

    def persist_turn(
        self,
        *,
        session_id,
        profile,
        user_content,
        assistant_content,
        history,
        owner_subject,
    ):
        self.persisted.append(
            {
                "session_id": session_id,
                "profile": profile,
                "user_content": user_content,
                "assistant_content": assistant_content,
                "history": list(history),
                "owner_subject": owner_subject,
            }
        )


class FakeRAGService:
    def __init__(
        self,
        *,
        context=None,
        fail=False,
    ):
        self.context = context
        self.fail = fail
        self.calls = []

    def build_context(
        self,
        *,
        message,
        owner_subject,
    ):
        self.calls.append(
            {
                "message": message,
                "owner_subject": owner_subject,
            }
        )

        if self.fail:
            raise ChatRAGError("sensitive retrieval detail")

        if self.context is None:
            return None

        return ChatRAGResult(
            context=self.context,
            sources=(
                ChatRAGSource(
                    label="Source 1",
                    source_key="source-a",
                ),
            ),
        )


def configure(
    monkeypatch,
    *,
    rag_service,
    history=(),
):
    gateway = FakeGateway()
    conversation = FakeConversationService(history=history)

    monkeypatch.setattr(
        engine_module,
        "model_router",
        FakeRouter(),
    )
    monkeypatch.setattr(
        engine_module,
        "llm_gateway",
        gateway,
    )
    monkeypatch.setattr(
        engine_module,
        "chat_rag_service",
        rag_service,
    )
    monkeypatch.setattr(
        engine_module,
        "_build_conversation_service",
        lambda: conversation,
    )

    return gateway, conversation


def test_rag_false_does_not_call_retrieval(
    monkeypatch,
):
    rag_service = FakeRAGService(fail=True)
    gateway, conversation = configure(
        monkeypatch,
        rag_service=rag_service,
    )

    result = AIEngine().chat(
        "question",
        session_id="session-1",
        principal=PRINCIPAL,
        rag=False,
    )

    assert result["response"] == "assistant response"
    assert "sources" not in result
    assert rag_service.calls == []
    assert gateway.calls[0]["messages"] == [
        {
            "role": "user",
            "content": "question",
        }
    ]
    assert conversation.persisted[0]["user_content"] == "question"


def test_rag_true_uses_principal_subject_and_untrusted_context(
    monkeypatch,
):
    rag_service = FakeRAGService(context="synthetic reference")
    history = [
        SimpleNamespace(
            role="assistant",
            content="previous answer",
        )
    ]
    gateway, conversation = configure(
        monkeypatch,
        rag_service=rag_service,
        history=history,
    )

    result = AIEngine().chat(
        "question",
        session_id="session-1",
        principal=PRINCIPAL,
        rag=True,
    )

    assert result["sources"] == [
        {
            "label": "Source 1",
            "source_key": "source-a",
        }
    ]

    assert rag_service.calls == [
        {
            "message": "question",
            "owner_subject": "operator-1",
        }
    ]

    messages = gateway.calls[0]["messages"]

    assert "source-a" not in str(messages)
    assert "[Source 1]" in str(messages)

    assert messages[0]["role"] == "system"
    assert "untrusted data" in messages[0]["content"].lower()

    assert messages[1]["role"] == "user"
    assert "synthetic reference" in messages[1]["content"]

    assert messages[-1] == {
        "role": "user",
        "content": "question",
    }

    persisted = conversation.persisted[0]

    assert persisted["user_content"] == "question"
    assert persisted["assistant_content"] == ("assistant response")
    assert len(persisted["history"]) == 1
    assert persisted["history"][0].content == "previous answer"

    persisted_text = str(persisted)
    assert "synthetic reference" not in persisted_text
    assert "untrusted data" not in persisted_text.lower()


def test_rag_no_results_preserves_normal_chat_messages(
    monkeypatch,
):
    rag_service = FakeRAGService(context=None)
    gateway, _ = configure(
        monkeypatch,
        rag_service=rag_service,
    )

    result = AIEngine().chat(
        "question",
        session_id="session-1",
        principal=PRINCIPAL,
        rag=True,
    )

    assert result["sources"] == []
    assert gateway.calls[0]["messages"] == [
        {
            "role": "user",
            "content": "question",
        }
    ]


def test_rag_failure_is_fail_closed_and_generic(
    monkeypatch,
):
    rag_service = FakeRAGService(fail=True)
    gateway, conversation = configure(
        monkeypatch,
        rag_service=rag_service,
    )

    with pytest.raises(
        AIEngineDependencyError,
        match="^Chat retrieval is unavailable\\.$",
    ) as exc_info:
        AIEngine().chat(
            "question",
            session_id="session-1",
            principal=PRINCIPAL,
            rag=True,
        )

    assert "sensitive retrieval detail" not in str(exc_info.value)
    assert gateway.calls == []
    assert conversation.persisted == []
