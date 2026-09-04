import logging
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentExecutionEvent:
    execution_id: str
    agent_name: str
    duration_ms: float
    outcome: str
    error_type: str | None
    session_present: bool


class AgentExecutionObserver(Protocol):
    def record(
        self,
        event: AgentExecutionEvent,
    ) -> None: ...


class LoggingAgentExecutionObserver:
    def record(
        self,
        event: AgentExecutionEvent,
    ) -> None:
        log = logger.info if event.outcome == "succeeded" else logger.warning

        log(
            "agent_execution agent=%s outcome=%s duration_ms=%.3f error_type=%s session_present=%s",
            event.agent_name,
            event.outcome,
            event.duration_ms,
            event.error_type,
            event.session_present,
            extra={
                "execution_id": (event.execution_id),
            },
        )
