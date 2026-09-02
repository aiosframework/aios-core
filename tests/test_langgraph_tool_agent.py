import json

import pytest

from src.agents.base import (
    AgentApprovalRequiredError,
    AgentError,
    AgentRequest,
    AgentResult,
)
from src.agents.langgraph import (
    LangGraphToolAgent,
)
from src.agents.llm import LLMAgent
from src.llm.gateway import LLMToolCall
from src.security.base import Principal
from src.tools.calculator import CalculatorTool
from src.tools.llm_adapter import LLMToolAdapter
from src.tools.policy import (
    MetadataToolPolicy,
    ToolPolicyDecision,
)
from src.tools.registry import ToolRegistry
from src.tools.service import ToolService


def allow_policy(
    *tool_names: str,
) -> MetadataToolPolicy:
    return MetadataToolPolicy(
        tool_decisions={
            name: ToolPolicyDecision.ALLOW
            for name in tool_names
        }
    )


class FakeRouter:
    def select(
        self,
        profile: str,
    ) -> str:
        return "aios-free"


class FakeGateway:
    def __init__(
        self,
        results,
    ):
        self.results = list(results)
        self.calls = []

    def chat(
        self,
        messages,
        model=None,
        tools=None,
    ):
        self.calls.append(
            {
                "messages": [
                    dict(message)
                    for message in messages
                ],
                "model": model,
                "tools": tools,
            }
        )

        return self.results.pop(0)


class FakeConversationService:
    def __init__(self):
        self.load_calls = []
        self.persist_calls = []

    def load_history(
        self,
        session_id: str,
    ):
        self.load_calls.append(
            session_id
        )
        return []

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
                "assistant_content": (
                    assistant_content
                ),
                "history": list(history),
            }
        )


def build_agent(
    gateway,
    conversation_service=None,
    max_tool_rounds=3,
):
    registry = ToolRegistry()
    registry.register(
        CalculatorTool()
    )

    llm_agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
        profile="free",
        conversation_service=(
            conversation_service
        ),
    )

    return LangGraphToolAgent(
        name="assistant",
        agent=llm_agent,
        tool_service=ToolService(
            registry,
            policy=allow_policy(
                "calculator"
            ),
        ),
        tool_adapter=LLMToolAdapter(
            registry
        ),
        max_tool_rounds=max_tool_rounds,
    )


def tool_call(
    name="calculator",
    arguments=None,
    call_id="call-1",
):
    return LLMToolCall(
        id=call_id,
        name=name,
        arguments=arguments
        or {
            "operation": "multiply",
            "a": 6,
            "b": 7,
        },
    )


def test_graph_returns_normal_model_response():
    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": "plain response",
            }
        ]
    )

    agent = build_agent(
        gateway
    )

    result = agent.run(
        AgentRequest(
            message="hello"
        )
    )

    assert result == AgentResult(
        response="plain response",
        metadata={
            "agent": "assistant",
            "profile": "free",
            "model": "aios-free",
        },
    )

    assert len(gateway.calls) == 1
    assert (
        gateway.calls[0]["tools"][0].name
        == "calculator"
    )


def test_graph_executes_tool_and_returns_final_response():
    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call()
                ],
            },
            {
                "model": "aios-free",
                "response": "42",
            },
        ]
    )

    agent = build_agent(
        gateway
    )

    result = agent.run(
        AgentRequest(
            message="What is 6 times 7?"
        )
    )

    assert result.response == "42"
    assert len(gateway.calls) == 2

    second_messages = (
        gateway.calls[1]["messages"]
    )

    assert second_messages[0] == {
        "role": "user",
        "content": "What is 6 times 7?",
    }

    assert (
        second_messages[1]["role"]
        == "assistant"
    )

    raw_arguments = (
        second_messages[1]
        ["tool_calls"][0]
        ["function"]["arguments"]
    )

    assert json.loads(
        raw_arguments
    ) == {
        "operation": "multiply",
        "a": 6,
        "b": 7,
    }

    assert second_messages[2] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "name": "calculator",
        "content": "42",
    }


def test_graph_persists_only_final_turn():
    conversation = (
        FakeConversationService()
    )

    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call()
                ],
            },
            {
                "model": "aios-free",
                "response": (
                    "The answer is 42."
                ),
            },
        ]
    )

    agent = build_agent(
        gateway,
        conversation_service=conversation,
    )

    agent.run(
        AgentRequest(
            message="calculate",
            session_id="session-1",
        )
    )

    assert conversation.load_calls == [
        "session-1"
    ]

    assert conversation.persist_calls == [
        {
            "session_id": "session-1",
            "profile": "free",
            "user_content": "calculate",
            "assistant_content": (
                "The answer is 42."
            ),
            "history": [],
        }
    ]


def test_graph_maps_tool_failure_to_agent_error():
    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call(
                        arguments={
                            "operation": "divide",
                            "a": 1,
                            "b": 0,
                        }
                    )
                ],
            }
        ]
    )

    agent = build_agent(
        gateway
    )

    with pytest.raises(
        AgentError,
        match="division by zero",
    ):
        agent.run(
            AgentRequest(
                message="divide"
            )
        )


def test_graph_maps_unknown_tool_to_agent_error():
    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call(
                        name="missing-tool"
                    )
                ],
            }
        ]
    )

    agent = build_agent(
        gateway
    )

    with pytest.raises(
        AgentError,
        match="tool not registered: missing-tool",
    ):
        agent.run(
            AgentRequest(
                message="use missing tool"
            )
        )


def test_graph_enforces_maximum_tool_rounds():
    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call(
                        call_id="call-1"
                    )
                ],
            },
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call(
                        call_id="call-2"
                    )
                ],
            },
        ]
    )

    agent = build_agent(
        gateway,
        max_tool_rounds=1,
    )

    with pytest.raises(
        AgentError,
        match="Maximum tool rounds exceeded",
    ):
        agent.run(
            AgentRequest(
                message="keep calculating"
            )
        )

    assert len(gateway.calls) == 2


def test_graph_marks_tool_execution_as_session_scoped():
    from src.tools.observability import (
        ToolExecutionEvent,
    )

    class RecordingObserver:
        def __init__(self):
            self.events = []

        def record(
            self,
            event: ToolExecutionEvent,
        ) -> None:
            self.events.append(
                event
            )

    observer = RecordingObserver()

    registry = ToolRegistry()
    registry.register(
        CalculatorTool()
    )

    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call()
                ],
            },
            {
                "model": "aios-free",
                "response": "42",
            },
        ]
    )

    llm_agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
        profile="free",
        conversation_service=(
            FakeConversationService()
        ),
    )

    agent = LangGraphToolAgent(
        name="assistant",
        agent=llm_agent,
        tool_service=ToolService(
            registry,
            observer=observer,
            policy=allow_policy(
                "calculator"
            ),
        ),
        tool_adapter=LLMToolAdapter(
            registry
        ),
    )

    agent.run(
        AgentRequest(
            message="calculate",
            session_id="session-1",
        )
    )

    assert len(observer.events) == 1
    assert (
        observer.events[0].tool_name
        == "calculator"
    )
    assert (
        observer.events[0].session_present
        is True
    )


def test_graph_context_cannot_bypass_required_approval():
    class CountingCalculatorTool(
        CalculatorTool
    ):
        def __init__(self):
            self.run_calls = 0

        def run(self, request):
            self.run_calls += 1
            return super().run(request)

    tool = CountingCalculatorTool()

    registry = ToolRegistry()
    registry.register(tool)

    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call()
                ],
            }
        ]
    )

    llm_agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
        profile="free",
    )

    agent = LangGraphToolAgent(
        name="assistant",
        agent=llm_agent,
        tool_service=ToolService(
            registry,
            policy=MetadataToolPolicy(
                tool_decisions={
                    "calculator": (
                        ToolPolicyDecision
                        .APPROVAL_REQUIRED
                    )
                }
            ),
        ),
        tool_adapter=LLMToolAdapter(
            registry
        ),
    )

    with pytest.raises(
        AgentError,
        match="requires approval",
    ):
        agent.run(
            AgentRequest(
                message="calculate",
                context={
                    "approved": True,
                    "is_admin": True,
                    "policy": "allow",
                },
            )
        )

    assert tool.run_calls == 0
    assert len(gateway.calls) == 1


def test_graph_context_cannot_bypass_denied_tool():
    class CountingCalculatorTool(
        CalculatorTool
    ):
        def __init__(self):
            self.run_calls = 0

        def run(self, request):
            self.run_calls += 1
            return super().run(request)

    tool = CountingCalculatorTool()

    registry = ToolRegistry()
    registry.register(tool)

    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call()
                ],
            }
        ]
    )

    llm_agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
        profile="free",
    )

    agent = LangGraphToolAgent(
        name="assistant",
        agent=llm_agent,
        tool_service=ToolService(
            registry,
            policy=MetadataToolPolicy(
                tool_decisions={
                    "calculator": (
                        ToolPolicyDecision.DENY
                    )
                }
            ),
        ),
        tool_adapter=LLMToolAdapter(
            registry
        ),
    )

    with pytest.raises(
        AgentError,
        match="not authorized",
    ):
        agent.run(
            AgentRequest(
                message="calculate",
                context={
                    "approved": True,
                    "is_admin": True,
                    "policy": "allow",
                },
            )
        )

    assert tool.run_calls == 0
    assert len(gateway.calls) == 1


def test_graph_preserves_tool_approval_required_signal():
    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call()
                ],
            }
        ]
    )

    registry = ToolRegistry()
    registry.register(
        CalculatorTool()
    )

    llm_agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
        profile="free",
        conversation_service=(
            FakeConversationService()
        ),
    )

    agent = LangGraphToolAgent(
        name="assistant",
        agent=llm_agent,
        tool_service=ToolService(
            registry,
            policy=MetadataToolPolicy(
                tool_decisions={
                    "calculator": (
                        ToolPolicyDecision
                        .APPROVAL_REQUIRED
                    ),
                }
            ),
        ),
        tool_adapter=LLMToolAdapter(
            registry
        ),
    )

    with pytest.raises(
        AgentApprovalRequiredError,
        match="requires approval",
    ):
        agent.run(
            AgentRequest(
                message="calculate",
            )
        )

def test_graph_preserves_tool_authorization_signal():
    from src.agents.base import (
        AgentAuthorizationError,
    )

    registry = ToolRegistry()
    registry.register(
        CalculatorTool()
    )

    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call()
                ],
            }
        ]
    )

    llm_agent = LLMAgent(
        name="assistant",
        gateway=gateway,
        router=FakeRouter(),
        profile="free",
        conversation_service=(
            FakeConversationService()
        ),
    )

    agent = LangGraphToolAgent(
        name="assistant",
        agent=llm_agent,
        tool_service=ToolService(
            registry,
            policy=MetadataToolPolicy(
                tool_decisions={
                    "calculator": (
                        ToolPolicyDecision.DENY
                    ),
                }
            ),
        ),
        tool_adapter=LLMToolAdapter(
            registry
        ),
    )

    with pytest.raises(
        AgentAuthorizationError,
        match="not authorized",
    ):
        agent.run(
            AgentRequest(
                message="calculate",
            )
        )



def test_graph_propagates_trusted_principal_to_tool_request(
    monkeypatch,
):
    gateway = FakeGateway(
        [
            {
                "model": "aios-free",
                "response": None,
                "tool_calls": [
                    tool_call()
                ],
            },
            {
                "model": "aios-free",
                "response": "42",
            },
        ]
    )

    agent = build_agent(
        gateway
    )

    captured_requests = []
    original_run = agent.tool_service.run

    def recording_run(
        name,
        request,
        *,
        session_present=False,
    ):
        captured_requests.append(
            request
        )

        return original_run(
            name,
            request,
            session_present=session_present,
        )

    monkeypatch.setattr(
        agent.tool_service,
        "run",
        recording_run,
    )

    principal = Principal(
        subject="operator-1",
        roles=frozenset(
            {
                "operator",
            }
        ),
    )

    untrusted_context = {
        "subject": "spoofed-user",
        "roles": [
            "approver",
        ],
        "approved": True,
    }

    agent.run(
        AgentRequest(
            message="calculate",
            principal=principal,
            context=untrusted_context,
        )
    )

    assert len(captured_requests) == 1

    tool_request = captured_requests[0]

    assert tool_request.principal is principal
    assert (
        tool_request.principal.subject
        == "operator-1"
    )
    assert tool_request.principal.roles == frozenset(
        {
            "operator",
        }
    )

    assert (
        tool_request.context
        == untrusted_context
    )
    assert (
        tool_request.context["subject"]
        == "spoofed-user"
    )
    assert (
        tool_request.context["approved"]
        is True
    )
