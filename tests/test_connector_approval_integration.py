from dataclasses import replace
from datetime import (
    UTC,
    datetime,
    timedelta,
)
from uuid import uuid4

import pytest

from src.approvals.base import (
    ApprovalConsumptionError,
    ApprovalDecisionError,
    ApprovalRecord,
    ApprovalStatus,
    fingerprint_tool_arguments,
)
from src.connectors.base import (
    ConnectorExecutionError,
    ConnectorRequest,
    ConnectorResult,
)
from src.connectors.lifecycle import (
    ConnectorLifecycleManager,
)
from src.connectors.registry import (
    ConnectorRegistry,
)
from src.connectors.tool_adapter import (
    ConnectorToolConfig,
    build_connector_tool_registration,
)
from src.security.authorization import (
    Capability,
)
from src.security.base import Principal
from src.tools.base import (
    ToolCategory,
    ToolRequest,
    ToolRiskLevel,
)
from src.tools.policy import (
    ToolPolicyDecision,
)
from src.tools.security_contract import (
    build_tool_security_contract,
)
from src.tools.service import (
    ToolApprovalRequiredError,
    ToolAuthorizationError,
    ToolExecutionError,
    ToolService,
)

OPERATOR = Principal(
    subject="connector-integration-operator",
    roles=frozenset({"operator"}),
)


class LocalSyntheticConnector:
    name = "local-synthetic"
    description = "Local synthetic approval integration connector."

    def __init__(self):
        self.started = False
        self.events = []
        self.requests = []

    def start(self):
        self.started = True
        self.events.append("start")

    def close(self):
        self.started = False
        self.events.append("close")

    def invoke(
        self,
        request: ConnectorRequest,
    ) -> ConnectorResult:
        if not self.started:
            raise ConnectorExecutionError("connector is not started")

        self.events.append("invoke")
        self.requests.append(request)

        return ConnectorResult(output={"echo": dict(request.arguments)})


class FakeApprovalRepository:
    def __init__(self):
        self.records = {}

    def create(
        self,
        *,
        requester_subject,
        tool_name,
        arguments,
        session_id=None,
    ):
        now = datetime.now(UTC)

        record = ApprovalRecord(
            approval_id=str(uuid4()),
            requester_subject=(requester_subject),
            tool_name=(tool_name.strip().lower()),
            arguments_sha256=(fingerprint_tool_arguments(arguments)),
            session_id=session_id,
            status=(ApprovalStatus.PENDING),
            decided_by_subject=None,
            created_at=now,
            expires_at=(now + timedelta(minutes=15)),
            decided_at=None,
            consumed_at=None,
        )

        self.records[record.approval_id] = record

        return record

    def approve(
        self,
        *,
        approval_id,
        decided_by_subject,
    ):
        record = self.records[approval_id]

        if record.status is not ApprovalStatus.PENDING:
            raise ApprovalDecisionError("Approval decision is not available.")

        updated = replace(
            record,
            status=(ApprovalStatus.APPROVED),
            decided_by_subject=(decided_by_subject),
            decided_at=datetime.now(UTC),
        )

        self.records[approval_id] = updated

        return updated

    def consume(
        self,
        *,
        approval_id,
        requester_subject,
        tool_name,
        arguments,
        session_id=None,
    ):
        record = self.records[approval_id]

        valid = (
            record.status is ApprovalStatus.APPROVED
            and record.requester_subject == requester_subject
            and record.tool_name == tool_name.strip().lower()
            and record.arguments_sha256 == fingerprint_tool_arguments(arguments)
            and record.session_id == session_id
            and record.expires_at > datetime.now(UTC)
        )

        if not valid:
            raise ApprovalConsumptionError("Approval is not consumable.")

        updated = replace(
            record,
            status=(ApprovalStatus.CONSUMED),
            consumed_at=datetime.now(UTC),
        )

        self.records[approval_id] = updated

        return updated


def connector_service(
    connector,
    approval_repository,
):
    registration = build_connector_tool_registration(
        connector,
        ConnectorToolConfig(
            name=("local-synthetic-tool"),
            description=("Local synthetic medium-risk tool."),
            parameters={
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                    },
                },
                "required": [
                    "value",
                ],
                "additionalProperties": (False),
            },
            category=(ToolCategory.EXTERNAL_IO),
            risk_level=(ToolRiskLevel.MEDIUM),
            required_capability=(Capability.TOOL_EXTERNAL_IO),
            decision=(ToolPolicyDecision.ALLOW),
        ),
    )

    contract = build_tool_security_contract(
        [
            registration,
        ],
        minimum_approval_risk=(ToolRiskLevel.MEDIUM),
    )

    return ToolService(
        contract.registry,
        policy=contract.policy,
        approval_repository=(approval_repository),
    )


def test_connector_end_to_end_approval_and_lifecycle():
    connector = LocalSyntheticConnector()

    registry = ConnectorRegistry()
    registry.register(connector)

    lifecycle = ConnectorLifecycleManager(registry)

    approvals = FakeApprovalRepository()

    service = connector_service(
        connector,
        approvals,
    )

    lifecycle.start()

    arguments = {
        "value": 42,
    }

    try:
        with pytest.raises(ToolApprovalRequiredError) as required:
            service.run(
                "local-synthetic-tool",
                ToolRequest(
                    arguments=arguments,
                    principal=OPERATOR,
                    session_id="session-1",
                    context={
                        "is_admin": True,
                        "approval": True,
                    },
                ),
            )

        approval_id = required.value.approval_id

        assert approval_id is not None

        assert connector.events == ["start"]

        pending = approvals.records[approval_id]

        assert pending.status is ApprovalStatus.PENDING

        approvals.approve(
            approval_id=approval_id,
            decided_by_subject=("approval-decider"),
        )

        result = service.run(
            "local-synthetic-tool",
            ToolRequest(
                arguments=arguments,
                principal=OPERATOR,
                session_id="session-1",
                approval_id=approval_id,
                context={
                    "is_admin": True,
                    "secret": "not-forwarded",
                },
            ),
        )

        assert result.output == {
            "echo": {
                "value": 42,
            }
        }

        assert connector.events == [
            "start",
            "invoke",
        ]

        assert len(connector.requests) == 1

        forwarded = connector.requests[0]

        assert forwarded.arguments == {
            "value": 42,
        }

        for forbidden in (
            "principal",
            "session_id",
            "approval_id",
            "context",
        ):
            assert not hasattr(
                forwarded,
                forbidden,
            )

        consumed = approvals.records[approval_id]

        assert consumed.status is ApprovalStatus.CONSUMED

        with pytest.raises(ToolAuthorizationError):
            service.run(
                "local-synthetic-tool",
                ToolRequest(
                    arguments=arguments,
                    principal=OPERATOR,
                    session_id="session-1",
                    approval_id=approval_id,
                ),
            )

        assert connector.events == [
            "start",
            "invoke",
        ]

    finally:
        lifecycle.close()

    assert connector.events == [
        "start",
        "invoke",
        "close",
    ]


def test_connector_failure_consumes_approval_before_side_effect_retry():
    connector = LocalSyntheticConnector()

    approvals = FakeApprovalRepository()

    service = connector_service(
        connector,
        approvals,
    )

    arguments = {
        "value": 7,
    }

    with pytest.raises(ToolApprovalRequiredError) as required:
        service.run(
            "local-synthetic-tool",
            ToolRequest(
                arguments=arguments,
                principal=OPERATOR,
                session_id="session-2",
            ),
        )

    approval_id = required.value.approval_id

    assert approval_id is not None

    approvals.approve(
        approval_id=approval_id,
        decided_by_subject=("approval-decider"),
    )

    # Lifecycle intentionally not started.
    # Approval is consumed before connector
    # execution, matching ToolService's
    # fail-secure replay semantics.
    with pytest.raises(
        ToolExecutionError,
        match="not started",
    ):
        service.run(
            "local-synthetic-tool",
            ToolRequest(
                arguments=arguments,
                principal=OPERATOR,
                session_id="session-2",
                approval_id=approval_id,
            ),
        )

    assert approvals.records[approval_id].status is ApprovalStatus.CONSUMED

    assert connector.requests == []

    with pytest.raises(ToolAuthorizationError):
        service.run(
            "local-synthetic-tool",
            ToolRequest(
                arguments=arguments,
                principal=OPERATOR,
                session_id="session-2",
                approval_id=approval_id,
            ),
        )
