import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.base import (
    Agent,
    AgentApprovalRequiredError,
    AgentAuthorizationError,
    AgentError,
    AgentRequest,
    AgentResult,
)
from src.agents.llm import (
    LLMAgent,
    LLMRunContext,
)
from src.llm.gateway import LLMToolCall
from src.tools.base import ToolRequest
from src.tools.llm_adapter import LLMToolAdapter
from src.tools.service import (
    ToolApprovalRequiredError,
    ToolAuthorizationError,
    ToolService,
    ToolServiceError,
)


class LangGraphState(TypedDict):
    request: AgentRequest
    result: AgentResult | None


class LangGraphAgent:
    def __init__(
        self,
        name: str,
        agent: Agent,
    ):
        self._name = name
        self.agent = agent
        self.graph = self._build_graph()

    @property
    def name(self) -> str:
        return self._name

    def _run_agent_node(
        self,
        state: LangGraphState,
    ) -> dict[str, AgentResult]:
        return {
            "result": self.agent.run(
                state["request"]
            )
        }

    def _build_graph(self):
        builder = StateGraph(
            LangGraphState
        )

        builder.add_node(
            "agent",
            self._run_agent_node,
        )

        builder.add_edge(
            START,
            "agent",
        )

        builder.add_edge(
            "agent",
            END,
        )

        return builder.compile()

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        state = self.graph.invoke(
            {
                "request": request,
                "result": None,
            }
        )

        result = state.get("result")

        if not isinstance(
            result,
            AgentResult,
        ):
            raise AgentError(
                f"LangGraph agent '{self.name}' "
                "returned an invalid result."
            )

        return result


class LangGraphToolState(TypedDict):
    request: AgentRequest
    context: LLMRunContext | None
    model_result: dict[str, object] | None
    result: AgentResult | None
    tool_rounds: int


class LangGraphToolAgent:
    def __init__(
        self,
        name: str,
        agent: LLMAgent,
        tool_service: ToolService,
        tool_adapter: LLMToolAdapter,
        max_tool_rounds: int = 3,
    ):
        if max_tool_rounds < 1:
            raise ValueError(
                "max_tool_rounds must be at least 1."
            )

        self._name = name
        self.agent = agent
        self.tool_service = tool_service
        self.tool_adapter = tool_adapter
        self.max_tool_rounds = max_tool_rounds
        self.graph = self._build_graph()

    @property
    def name(self) -> str:
        return self._name

    @staticmethod
    def _context(
        state: LangGraphToolState,
    ) -> LLMRunContext:
        context = state.get("context")

        if not isinstance(
            context,
            LLMRunContext,
        ):
            raise AgentError(
                "LangGraph tool agent has no LLM context."
            )

        return context

    @staticmethod
    def _model_result(
        state: LangGraphToolState,
    ) -> dict[str, object]:
        result = state.get("model_result")

        if not isinstance(result, dict):
            raise AgentError(
                "LangGraph tool agent has no model result."
            )

        return result

    @staticmethod
    def _tool_calls(
        model_result: dict[str, object],
    ) -> list[LLMToolCall]:
        raw_calls = model_result.get(
            "tool_calls"
        )

        if raw_calls is None:
            return []

        if (
            not isinstance(raw_calls, list)
            or not all(
                isinstance(call, LLMToolCall)
                for call in raw_calls
            )
        ):
            raise AgentError(
                "LLM returned invalid tool calls."
            )

        return raw_calls

    @staticmethod
    def _serialize_tool_output(
        output: object,
    ) -> str:
        if isinstance(output, str):
            return output

        try:
            return json.dumps(
                output,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise AgentError(
                "Tool returned output that cannot "
                "be sent to the model."
            ) from exc

    def _prepare_node(
        self,
        state: LangGraphToolState,
    ) -> dict[str, object]:
        return {
            "context": self.agent.prepare(
                state["request"]
            )
        }

    def _model_node(
        self,
        state: LangGraphToolState,
    ) -> dict[str, object]:
        context = self._context(state)

        return {
            "model_result": self.agent.complete(
                context,
                tools=self.tool_adapter.definitions(),
            )
        }

    def _route_after_model(
        self,
        state: LangGraphToolState,
    ) -> str:
        model_result = self._model_result(
            state
        )
        tool_calls = self._tool_calls(
            model_result
        )

        if not tool_calls:
            return "finalize"

        if (
            state["tool_rounds"]
            >= self.max_tool_rounds
        ):
            raise AgentError(
                "Maximum tool rounds exceeded."
            )

        return "tools"

    def _tools_node(
        self,
        state: LangGraphToolState,
    ) -> dict[str, object]:
        context = self._context(state)
        model_result = self._model_result(
            state
        )
        tool_calls = self._tool_calls(
            model_result
        )

        assistant_calls = []

        for call in tool_calls:
            assistant_calls.append(
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(
                            dict(call.arguments),
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        ),
                    },
                }
            )

        context.messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": assistant_calls,
            }
        )

        for call in tool_calls:
            try:
                tool_result = self.tool_service.run(
                    call.name,
                    ToolRequest(
                        arguments=call.arguments,
                        principal=context.request.principal,
                        context=context.request.context,
                    ),
                    session_present=(
                        context.request.session_id
                        is not None
                    ),
                )
            except ToolApprovalRequiredError as exc:
                raise AgentApprovalRequiredError(
                    str(exc)
                ) from exc
            except ToolAuthorizationError as exc:
                raise AgentAuthorizationError(
                    str(exc)
                ) from exc
            except ToolServiceError as exc:
                raise AgentError(
                    str(exc)
                ) from exc

            context.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": (
                        self._serialize_tool_output(
                            tool_result.output
                        )
                    ),
                }
            )

        return {
            "tool_rounds": (
                state["tool_rounds"] + 1
            )
        }

    def _finalize_node(
        self,
        state: LangGraphToolState,
    ) -> dict[str, AgentResult]:
        context = self._context(state)
        model_result = self._model_result(
            state
        )

        return {
            "result": self.agent.finalize(
                context,
                model_result.get(
                    "response"
                ),
            )
        }

    def _build_graph(self):
        builder = StateGraph(
            LangGraphToolState
        )

        builder.add_node(
            "prepare",
            self._prepare_node,
        )
        builder.add_node(
            "model",
            self._model_node,
        )
        builder.add_node(
            "tools",
            self._tools_node,
        )
        builder.add_node(
            "finalize",
            self._finalize_node,
        )

        builder.add_edge(
            START,
            "prepare",
        )
        builder.add_edge(
            "prepare",
            "model",
        )

        builder.add_conditional_edges(
            "model",
            self._route_after_model,
            {
                "tools": "tools",
                "finalize": "finalize",
            },
        )

        builder.add_edge(
            "tools",
            "model",
        )
        builder.add_edge(
            "finalize",
            END,
        )

        return builder.compile()

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        state = self.graph.invoke(
            {
                "request": request,
                "context": None,
                "model_result": None,
                "result": None,
                "tool_rounds": 0,
            }
        )

        result = state.get("result")

        if not isinstance(
            result,
            AgentResult,
        ):
            raise AgentError(
                f"LangGraph tool agent '{self.name}' "
                "returned an invalid result."
            )

        return result
