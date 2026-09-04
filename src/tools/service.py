import logging
from time import perf_counter
from uuid import (
    UUID,
)

from src.approvals.base import (
    ApprovalConsumptionError,
    ApprovalRepositoryError,
    ApprovalValidationError,
)
from src.approvals.postgres_repository import PostgresApprovalRepository
from src.core.execution import ExecutionContext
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


class ToolAuthorizationError(ToolServiceError):
    pass


class ToolApprovalRequiredError(ToolServiceError):
    def __init__(
        self,
        message: str,
        *,
        approval_id: str | None = None,
        execution_id: str | None = None,
    ):
        super().__init__(message)

        self.approval_id = approval_id
        self.execution_id = execution_id


class ToolService:
    def __init__(
        self,
        registry: ToolRegistry,
        observer: ToolExecutionObserver | None = None,
        policy: ToolPolicy | None = None,
        approval_repository: (PostgresApprovalRepository | None) = None,
    ):
        self.registry = registry
        self.observer = observer
        self.policy = policy or DenyAllToolPolicy()
        self.approval_repository = approval_repository

    def _record(
        self,
        *,
        execution_id: str,
        tool_name: str,
        started_at: float,
        success: bool,
        error_type: str | None,
        session_present: bool,
        policy_result: (ToolPolicyResult | None),
    ) -> None:
        if self.observer is None:
            return

        event = ToolExecutionEvent(
            execution_id=execution_id,
            tool_name=tool_name,
            duration_ms=(perf_counter() - started_at) * 1000,
            success=success,
            error_type=error_type,
            session_present=(session_present),
            policy_decision=(policy_result.decision.value if policy_result is not None else None),
            policy_source=(policy_result.source.value if policy_result is not None else None),
        )

        try:
            self.observer.record(event)
        except Exception:  # noqa: BLE001
            logger.warning("Tool execution observer failed.")

    def _evaluate_policy(
        self,
        tool: Tool,
        request: ToolRequest,
    ) -> ToolPolicyResult:
        policy_input = ToolPolicyInput(
            name=tool.name.strip().lower(),
            category=tool.category,
            risk_level=tool.risk_level,
            principal=request.principal,
        )

        return self.policy.evaluate(policy_input)

    @staticmethod
    def _approval_execution_id(
        approval: object,
    ) -> str:
        approval_id = getattr(
            approval,
            "approval_id",
            None,
        )

        execution_id = getattr(
            approval,
            "execution_id",
            None,
        )

        if (
            not isinstance(
                approval_id,
                str,
            )
            or not approval_id.strip()
            or not isinstance(
                execution_id,
                str,
            )
            or not execution_id.strip()
        ):
            raise ToolExecutionError("Approval repository returned invalid correlation metadata.")

        try:
            normalized_execution_id = str(UUID(execution_id.strip()))
        except ValueError as exc:
            raise ToolExecutionError(
                "Approval repository returned invalid correlation metadata."
            ) from exc

        if normalized_execution_id == approval_id.strip().lower():
            raise ToolExecutionError("Approval repository returned invalid correlation metadata.")

        return normalized_execution_id

    def _authorize(
        self,
        *,
        tool: Tool,
        request: ToolRequest,
        result: ToolPolicyResult,
        execution_context: (ExecutionContext),
    ) -> None:
        if result.decision is ToolPolicyDecision.ALLOW:
            return

        if result.decision is not (ToolPolicyDecision.APPROVAL_REQUIRED):
            raise ToolAuthorizationError(result.reason or ("Tool execution is not authorized."))

        repository = self.approval_repository

        if repository is None:
            raise ToolApprovalRequiredError(
                result.reason or ("Tool execution requires approval."),
                execution_id=(execution_context.execution_id),
            )

        principal = request.principal

        if principal is None:
            raise ToolAuthorizationError("Tool execution is not authorized.")

        if request.approval_id is not None:
            try:
                approval = repository.consume(
                    approval_id=(request.approval_id),
                    requester_subject=(principal.subject),
                    tool_name=(tool.name),
                    arguments=(request.arguments),
                    session_id=(request.session_id),
                )
            except (
                ApprovalConsumptionError,
                ApprovalValidationError,
            ) as exc:
                raise (ToolAuthorizationError("Tool execution is not authorized.")) from exc
            except ApprovalRepositoryError as exc:
                raise ToolExecutionError("Approval repository operation failed.") from exc

            execution_context.adopt_persisted(self._approval_execution_id(approval))

            return

        try:
            approval = repository.create(
                requester_subject=(principal.subject),
                tool_name=tool.name,
                arguments=(request.arguments),
                session_id=(request.session_id),
            )
        except ApprovalValidationError as exc:
            raise ToolAuthorizationError("Tool execution is not authorized.") from exc
        except ApprovalRepositoryError as exc:
            raise ToolExecutionError("Approval repository operation failed.") from exc

        execution_context.adopt_persisted(self._approval_execution_id(approval))

        raise ToolApprovalRequiredError(
            result.reason or ("Tool execution requires approval."),
            approval_id=(approval.approval_id),
            execution_id=(execution_context.execution_id),
        )

    def run(
        self,
        name: str,
        request: ToolRequest,
        *,
        session_present: bool = False,
        execution_context: (ExecutionContext | None) = None,
    ) -> ToolResult:
        started_at = perf_counter()

        active_execution_context = (
            execution_context if execution_context is not None else ExecutionContext()
        )

        observed_name = "<unknown>"

        policy_result: ToolPolicyResult | None = None

        try:
            try:
                tool = self.registry.get(name)
                observed_name = tool.name.strip().lower()
            except ToolRegistryError as exc:
                raise ToolNotFoundError(str(exc)) from exc

            policy_result = self._evaluate_policy(
                tool,
                request,
            )

            self._authorize(
                tool=tool,
                request=request,
                result=policy_result,
                execution_context=(active_execution_context),
            )

            try:
                result = tool.run(request)
            except ToolError as exc:
                raise ToolExecutionError(str(exc)) from exc

            if not isinstance(
                result,
                ToolResult,
            ):
                raise ToolExecutionError(f"tool '{observed_name}' returned an invalid result.")

        except Exception as exc:
            self._record(
                execution_id=(active_execution_context.execution_id),
                tool_name=(observed_name),
                started_at=started_at,
                success=False,
                error_type=(type(exc).__name__),
                session_present=(session_present),
                policy_result=(policy_result),
            )

            raise

        self._record(
            execution_id=(active_execution_context.execution_id),
            tool_name=(observed_name),
            started_at=started_at,
            success=True,
            error_type=None,
            session_present=(session_present),
            policy_result=(policy_result),
        )

        return result
