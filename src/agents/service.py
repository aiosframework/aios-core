import logging
from time import perf_counter

from src.agents.base import (
    AgentApprovalRequiredError,
    AgentAuthorizationError,
    AgentError,
    AgentRequest,
    AgentResult,
)
from src.agents.observability import (
    AgentExecutionEvent,
    AgentExecutionObserver,
)
from src.agents.registry import (
    AgentRegistry,
    AgentRegistryError,
)

logger = logging.getLogger(__name__)


class AgentServiceError(RuntimeError):
    pass


class AgentNotFoundError(AgentServiceError):
    pass


class AgentExecutionError(AgentServiceError):
    pass


class AgentApprovalRequiredServiceError(AgentServiceError):
    def __init__(
        self,
        message: str,
        *,
        approval_id: str | None = None,
    ):
        super().__init__(message)
        self.approval_id = approval_id


class AgentAuthorizationServiceError(AgentServiceError):
    pass


class AgentService:
    def __init__(self, registry: AgentRegistry, *, observer: AgentExecutionObserver | None = None):
        self.registry = registry
        self.observer = observer

    def _record(
        self,
        *,
        request: AgentRequest,
        agent_name: str,
        started_at: float,
        outcome: str,
        error_type: str | None,
    ) -> None:
        if self.observer is None:
            return

        event = AgentExecutionEvent(
            execution_id=(request.execution_context.execution_id),
            agent_name=agent_name,
            duration_ms=(perf_counter() - started_at) * 1000,
            outcome=outcome,
            error_type=error_type,
            session_present=(request.session_id is not None),
        )

        try:
            self.observer.record(event)
        except Exception:  # noqa: BLE001
            logger.warning("Agent execution observer failed.")

    def run(
        self,
        name: str,
        request: AgentRequest,
    ) -> AgentResult:
        started_at = perf_counter()

        observed_name = "<unknown>"

        try:
            try:
                agent = self.registry.get(name)
            except AgentRegistryError as exc:
                raise AgentNotFoundError(str(exc)) from exc

            observed_name = name.strip().lower() or "<unknown>"

            try:
                result = agent.run(request)
            except AgentApprovalRequiredError as exc:
                raise (
                    AgentApprovalRequiredServiceError(
                        str(exc),
                        approval_id=(exc.approval_id),
                    )
                ) from exc
            except AgentAuthorizationError as exc:
                raise (AgentAuthorizationServiceError(str(exc))) from exc
            except AgentError as exc:
                raise AgentExecutionError(str(exc)) from exc

            if not isinstance(
                result,
                AgentResult,
            ):
                raise AgentExecutionError(f"agent '{observed_name}' returned an invalid result.")

        except Exception as exc:
            outcome = (
                "approval_required"
                if isinstance(
                    exc,
                    AgentApprovalRequiredServiceError,
                )
                else "failed"
            )

            self._record(
                request=request,
                agent_name=observed_name,
                started_at=started_at,
                outcome=outcome,
                error_type=(type(exc).__name__),
            )

            raise

        self._record(
            request=request,
            agent_name=observed_name,
            started_at=started_at,
            outcome="succeeded",
            error_type=None,
        )

        return result
