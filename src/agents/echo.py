from src.agents.base import (
    AgentRequest,
    AgentResult,
)


class EchoAgent:
    @property
    def name(self) -> str:
        return "echo"

    def run(
        self,
        request: AgentRequest,
    ) -> AgentResult:
        return AgentResult(
            response=request.message,
            metadata={
                "agent": self.name,
            },
        )
