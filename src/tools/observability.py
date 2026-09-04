import logging
from dataclasses import (
    dataclass,
    field,
)
from typing import Protocol
from uuid import uuid4

logger = logging.getLogger("aios.tools")


@dataclass(frozen=True)
class ToolExecutionEvent:
    tool_name: str
    duration_ms: float
    success: bool
    error_type: str | None
    session_present: bool
    policy_decision: str | None = None
    policy_source: str | None = None
    execution_id: str = field(default_factory=lambda: str(uuid4()))


class ToolExecutionObserver(Protocol):
    def record(
        self,
        event: ToolExecutionEvent,
    ) -> None: ...


class LoggingToolExecutionObserver:
    def record(
        self,
        event: ToolExecutionEvent,
    ) -> None:
        log = logger.info if event.success else logger.warning

        log(
            "tool_execution tool=%s "
            "success=%s "
            "duration_ms=%.3f "
            "error_type=%s "
            "session_present=%s "
            "policy_decision=%s "
            "policy_source=%s",
            event.tool_name,
            event.success,
            event.duration_ms,
            event.error_type,
            event.session_present,
            event.policy_decision,
            event.policy_source,
            extra={
                "execution_id": (event.execution_id),
            },
        )
