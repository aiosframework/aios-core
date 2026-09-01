import logging
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ToolExecutionEvent:
    tool_name: str
    duration_ms: float
    success: bool
    error_type: str | None
    session_present: bool


class ToolExecutionObserver(Protocol):
    def record(
        self,
        event: ToolExecutionEvent,
    ) -> None: ...


class LoggingToolExecutionObserver:
    def __init__(
        self,
        logger: logging.Logger | None = None,
    ):
        self.logger = (
            logger
            or logging.getLogger("aios.tools")
        )

    def record(
        self,
        event: ToolExecutionEvent,
    ) -> None:
        log = (
            self.logger.info
            if event.success
            else self.logger.warning
        )

        log(
            "tool_execution "
            "tool=%s "
            "success=%s "
            "duration_ms=%.3f "
            "error_type=%s "
            "session_present=%s",
            event.tool_name,
            event.success,
            event.duration_ms,
            event.error_type or "-",
            event.session_present,
        )
