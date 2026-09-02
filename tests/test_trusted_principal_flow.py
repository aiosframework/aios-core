import src.core.engine as engine_module
from src.agents.base import AgentResult
from src.security.base import Principal


class RecordingAgentService:
    def __init__(self):
        self.name = None
        self.request = None

    def run(self, name, request):
        self.name = name
        self.request = request
        return AgentResult(
            response="ok",
        )


def test_engine_keeps_trusted_principal_separate_from_context(
    monkeypatch,
):
    service = RecordingAgentService()

    monkeypatch.setattr(
        engine_module,
        "_build_agent_service",
        lambda: service,
    )

    principal = Principal(
        subject="operator-1",
        roles=frozenset({"operator"}),
    )

    untrusted_context = {
        "subject": "spoofed-user",
        "roles": ["approver"],
    }

    result = engine_module.engine.run_agent(
        "echo",
        "hello",
        context=untrusted_context,
        principal=principal,
    )

    assert result["response"] == "ok"
    assert service.request is not None
    assert service.request.principal is principal
    assert service.request.context == untrusted_context
    assert (
        service.request.principal.subject
        == "operator-1"
    )
