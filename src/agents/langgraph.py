from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.base import (
    Agent,
    AgentError,
    AgentRequest,
    AgentResult,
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
