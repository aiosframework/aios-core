import logging
from time import perf_counter

from src.tools.base import (
    Tool,
    ToolError,
    ToolRequest,
    ToolResult,
)
from src.tools.observability import (
    ToolExecutionEvent,
    ToolExecutionObserver,
)
from src.tools.policy import (
    DenyAllToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyInput,
    ToolPolicyResult,
)
from src.tools.registry import (
    ToolRegistry,
    ToolRegistryError,
)

logger = logging.getLogger(__name__)


class ToolServiceError(RuntimeError):
    pass


class ToolNotFoundError(ToolServiceError):
    pass


class ToolExecutionError(ToolServiceError):
    pass


class ToolAuthorizationError(
    ToolServiceError
):
    pass


class ToolApprovalRequiredError(
    ToolServiceError
):
    pass


class ToolService:
    def __init__(
        self,
        registry: ToolRegistry,
        observer: ToolExecutionObserver | None = None,
        policy: ToolPolicy | None = None,
    ):
        self.registry = registry
        self.observer = observer
        self.policy = (
            policy
            or DenyAllToolPolicy()
        )

    def _record(
        self,
        *,
        tool_name: str,
        started_at: float,
        success: bool,
        error_type: str | None,
        session_present: bool,
        policy_result: ToolPolicyResult | None,
    ) -> None:
        if self.observer is None:
            return

        event = ToolExecutionEvent(
            tool_name=tool_name,
            duration_ms=(
                perf_counter() - started_at
            )
            * 1000,
            success=success,
            error_type=error_type,
            session_present=session_present,
            policy_decision=(
                policy_result.decision.value
                if policy_result is not None
                else None
            ),
            policy_source=(
                policy_result.source.value
                if policy_result is not None
                else None
            ),
        )

        try:
            self.observer.record(event)
        except Exception:
            logger.warning(
                "Tool execution observer failed.",
                exc_info=True,
            )

    def _evaluate_policy(
        self,
        tool: Tool,
    ) -> ToolPolicyResult:
        policy_input = ToolPolicyInput(
            name=tool.name.strip().lower(),
            category=tool.category,
            risk_level=tool.risk_level,
        )

        return self.policy.evaluate(
            policy_input
        )

    @staticmethod
    def _authorize(
        result: ToolPolicyResult,
    ) -> None:
        if (
            result.decision
            is ToolPolicyDecision.ALLOW
        ):
            return

        if (
            result.decision
            is ToolPolicyDecision.APPROVAL_REQUIRED
        ):
            raise ToolApprovalRequiredError(
                result.reason
                or (
                    "Tool execution "
                    "requires approval."
                )
            )

        raise ToolAuthorizationError(
            result.reason
            or (
                "Tool execution "
                "is not authorized."
            )
        )

    def run(
        self,
        name: str,
        request: ToolRequest,
        *,
        session_present: bool = False,
    ) -> ToolResult:
        started_at = perf_counter()
        normalized_name = (
            name.strip().lower()
            or "<empty>"
        )
        policy_result: ToolPolicyResult | None = None

        try:
            try:
                tool = self.registry.get(name)
            except ToolRegistryError as exc:
                raise ToolNotFoundError(
                    str(exc)
                ) from exc

            policy_result = self._evaluate_policy(
                tool
            )
            self._authorize(
                policy_result
            )

            try:
                result = tool.run(request)
            except ToolError as exc:
                raise ToolExecutionError(
                    str(exc)
                ) from exc

            if not isinstance(
                result,
                ToolResult,
            ):
                raise ToolExecutionError(
                    f"tool '{normalized_name}' "
                    "returned an invalid result."
                )

        except Exception as exc:
            self._record(
                tool_name=normalized_name,
                started_at=started_at,
                success=False,
                error_type=type(exc).__name__,
                session_present=session_present,
                policy_result=policy_result,
            )
            raise

        self._record(
            tool_name=normalized_name,
            started_at=started_at,
            success=True,
            error_type=None,
            session_present=session_present,
            policy_result=policy_result,
        )

        return result
