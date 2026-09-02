from dataclasses import replace
from datetime import UTC, datetime
from typing import ClassVar
from uuid import uuid4

import pytest

from src.approvals.base import (
    ApprovalConsumptionError,
    ApprovalRecord,
    ApprovalStatus,
)
from src.security.base import Principal
from src.tools.base import (
    ToolCategory,
    ToolError,
    ToolRequest,
    ToolResult,
    ToolRiskLevel,
)
from src.tools.policy import (
    MetadataToolPolicy,
    ToolPolicyDecision,
)
from src.tools.registry import ToolRegistry
from src.tools.service import (
    ToolApprovalRequiredError,
    ToolAuthorizationError,
    ToolExecutionError,
    ToolService,
)

PRINCIPAL = Principal(
    subject="approval-owner",
    roles=frozenset({"operator"}),
)


class CountingTool:
    name = "approval-tool"
    description = "approval test tool"
    parameters: ClassVar[dict[str, object]] = {}
    category = ToolCategory.COMPUTE
    risk_level = ToolRiskLevel.LOW

    def __init__(self):
        self.calls = 0

    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        self.calls += 1

        return ToolResult(output=42)


class FailingTool(CountingTool):
    def run(
        self,
        request: ToolRequest,
    ) -> ToolResult:
        self.calls += 1
        raise ToolError("execution failed")


class FakeApprovalRepository:
    def __init__(self):
        self.record = None
        self.arguments = None

    def create(
        self,
        *,
        requester_subject,
        tool_name,
        arguments,
        session_id=None,
    ):
        self.arguments = dict(arguments)

        self.record = ApprovalRecord(
            approval_id=str(uuid4()),
            requester_subject=(requester_subject),
            tool_name=tool_name,
            arguments_sha256="0" * 64,
            session_id=session_id,
            status=(ApprovalStatus.PENDING),
            decided_by_subject=None,
            created_at=datetime.now(UTC),
            expires_at=datetime.now(UTC),
            decided_at=None,
            consumed_at=None,
        )

        return self.record

    def consume(
        self,
        *,
        approval_id,
        requester_subject,
        tool_name,
        arguments,
        session_id=None,
    ):
        if (
            self.record is None
            or approval_id != self.record.approval_id
            or self.record.status is not ApprovalStatus.APPROVED
            or requester_subject != self.record.requester_subject
            or tool_name != self.record.tool_name
            or dict(arguments) != self.arguments
            or session_id != self.record.session_id
        ):
            raise ApprovalConsumptionError("Approval is not consumable.")

        self.record = replace(
            self.record,
            status=(ApprovalStatus.CONSUMED),
            consumed_at=datetime.now(UTC),
        )

        return self.record


def service_with_approval(
    *,
    tool=None,
):
    if tool is None:
        tool = CountingTool()

    registry = ToolRegistry()
    registry.register(tool)

    approvals = FakeApprovalRepository()

    service = ToolService(
        registry,
        policy=MetadataToolPolicy(
            tool_decisions={
                tool.name: (ToolPolicyDecision.APPROVAL_REQUIRED),
            }
        ),
        approval_repository=approvals,
    )

    return service, tool, approvals


def request():
    return ToolRequest(
        arguments={
            "value": 21,
        },
        principal=PRINCIPAL,
        session_id="session-1",
    )


def approve(
    approvals,
):
    approvals.record = replace(
        approvals.record,
        status=ApprovalStatus.APPROVED,
        decided_by_subject="approver",
        decided_at=datetime.now(UTC),
    )


def get_approval(
    service,
    value,
):
    with pytest.raises(
        ToolApprovalRequiredError,
        match="requires approval",
    ) as exc_info:
        service.run(
            "approval-tool",
            value,
        )

    assert exc_info.value.approval_id is not None

    return exc_info.value.approval_id


def test_required_approval_creates_server_record():
    service, tool, approvals = service_with_approval()

    approval_id = get_approval(
        service,
        request(),
    )

    assert approval_id == approvals.record.approval_id

    assert tool.calls == 0

    assert approvals.record.requester_subject == PRINCIPAL.subject

    assert approvals.record.session_id == "session-1"


def test_context_cannot_act_as_approval():
    service, tool, _ = service_with_approval()

    value = replace(
        request(),
        context={
            "approved": True,
            "is_admin": True,
            "approval_id": ("client-controlled"),
        },
    )

    with pytest.raises(
        ToolApprovalRequiredError,
    ):
        service.run(
            "approval-tool",
            value,
        )

    assert tool.calls == 0


def test_approved_call_is_consumed_before_execution():
    service, tool, approvals = service_with_approval()

    value = request()

    approval_id = get_approval(
        service,
        value,
    )

    approve(approvals)

    result = service.run(
        "approval-tool",
        replace(
            value,
            approval_id=approval_id,
        ),
    )

    assert result.output == 42
    assert tool.calls == 1

    assert approvals.record.status is ApprovalStatus.CONSUMED


def test_consumed_approval_cannot_be_reused():
    service, tool, approvals = service_with_approval()

    value = request()

    approval_id = get_approval(
        service,
        value,
    )

    approve(approvals)

    approved_request = replace(
        value,
        approval_id=approval_id,
    )

    service.run(
        "approval-tool",
        approved_request,
    )

    with pytest.raises(
        ToolAuthorizationError,
        match="not authorized",
    ):
        service.run(
            "approval-tool",
            approved_request,
        )

    assert tool.calls == 1


def test_foreign_principal_cannot_use_approval():
    service, tool, approvals = service_with_approval()

    value = request()

    approval_id = get_approval(
        service,
        value,
    )

    approve(approvals)

    foreign = Principal(
        subject="foreign-owner",
        roles=frozenset({"operator"}),
    )

    with pytest.raises(
        ToolAuthorizationError,
        match="not authorized",
    ):
        service.run(
            "approval-tool",
            replace(
                value,
                principal=foreign,
                approval_id=approval_id,
            ),
        )

    assert tool.calls == 0


def test_changed_arguments_cannot_use_approval():
    service, tool, approvals = service_with_approval()

    value = request()

    approval_id = get_approval(
        service,
        value,
    )

    approve(approvals)

    with pytest.raises(
        ToolAuthorizationError,
        match="not authorized",
    ):
        service.run(
            "approval-tool",
            replace(
                value,
                arguments={
                    "value": 22,
                },
                approval_id=approval_id,
            ),
        )

    assert tool.calls == 0


def test_changed_session_cannot_use_approval():
    service, tool, approvals = service_with_approval()

    value = request()

    approval_id = get_approval(
        service,
        value,
    )

    approve(approvals)

    with pytest.raises(
        ToolAuthorizationError,
        match="not authorized",
    ):
        service.run(
            "approval-tool",
            replace(
                value,
                session_id="session-2",
                approval_id=approval_id,
            ),
        )

    assert tool.calls == 0


def test_failed_tool_does_not_restore_consumed_approval():
    tool = FailingTool()

    service, _, approvals = service_with_approval(tool=tool)

    value = request()

    approval_id = get_approval(
        service,
        value,
    )

    approve(approvals)

    approved_request = replace(
        value,
        approval_id=approval_id,
    )

    with pytest.raises(
        ToolExecutionError,
        match="execution failed",
    ):
        service.run(
            "approval-tool",
            approved_request,
        )

    assert approvals.record.status is ApprovalStatus.CONSUMED

    with pytest.raises(
        ToolAuthorizationError,
    ):
        service.run(
            "approval-tool",
            approved_request,
        )

    assert tool.calls == 1
