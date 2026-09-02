import inspect
from dataclasses import replace
from datetime import (
    UTC,
    datetime,
    timedelta,
)
from uuid import uuid4

import pytest

import src.connectors.https_api as https_module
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
from src.tools.runtime import build_tool_runtime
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


# -----------------------------------------------------------------
# HTTPS credential + approval E2E.
# DNS and transport are synthetic.
# -----------------------------------------------------------------


def _approve_fake_repository(
    repository,
    approval_id,
    subject,
):
    method = repository.approve

    parameters = inspect.signature(method).parameters.values()

    positional = []
    keyword = {}

    principal = Principal(
        subject=subject,
        roles=frozenset({"operator"}),
    )

    for parameter in parameters:
        name = parameter.name.lower()

        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        if ("approval" in name and "id" in name) or name == "id":
            value = approval_id

        elif "principal" in name:
            value = principal

        elif any(
            token in name
            for token in (
                "subject",
                "approver",
                "decided_by",
                "actor",
            )
        ):
            value = subject

        elif parameter.default is not inspect.Parameter.empty:
            continue

        else:
            raise AssertionError(f"Unsupported fake approval parameter: {parameter.name}")

        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional.append(value)

        elif parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            keyword[parameter.name] = value

    return method(
        *positional,
        **keyword,
    )


def test_https_bearer_approval_e2e(
    monkeypatch,
):
    secret = "synthetic-server-token"

    resolver_calls = []
    connections = []

    class FakeResponse:
        status = 200

        @staticmethod
        def getheader(name):
            if name == "Content-Type":
                return "application/json"

            return None

        @staticmethod
        def read(amount):
            return b'{"ok":true}'[:amount]

    class FakeConnection:
        def __init__(
            self,
            *,
            host,
            resolved_ip,
            timeout,
        ):
            self.host = host
            self.resolved_ip = resolved_ip
            self.timeout = timeout
            self.requests = []
            self.closed = False

            connections.append(self)

        def request(
            self,
            method,
            target,
            *,
            headers,
        ):
            self.requests.append(
                (
                    method,
                    target,
                    dict(headers),
                )
            )

        @staticmethod
        def getresponse():
            return FakeResponse()

        def close(self):
            self.closed = True

    def fake_resolve(
        host,
        port,
    ):
        resolver_calls.append(
            (
                host,
                port,
            )
        )

        return "93.184.216.34"

    monkeypatch.setattr(
        https_module,
        "_resolve_public_ip",
        fake_resolve,
    )

    monkeypatch.setattr(
        https_module,
        "_PinnedHTTPSConnection",
        FakeConnection,
    )

    approvals = FakeApprovalRepository()

    runtime = build_tool_runtime(
        filesystem_enabled=False,
        filesystem_root=None,
        filesystem_max_read_bytes=65536,
        https_enabled=True,
        https_name="https-e2e",
        https_description=("Synthetic HTTPS E2E."),
        https_base_url=("https://api.example.com/v1"),
        https_allowed_hosts=("api.example.com"),
        https_timeout_seconds=5.0,
        https_max_response_bytes=1024,
        https_bearer_token=secret,
        approval_repository_instance=(approvals),
    )

    principal = Principal(
        subject="https-e2e-operator",
        roles=frozenset({"operator"}),
    )

    arguments = {
        "path": "items",
        "query": {
            "limit": "10",
        },
    }

    connector = runtime.connector_registry.get("https-e2e")

    runtime.connector_lifecycle.start()

    try:
        with pytest.raises(
            ToolApprovalRequiredError,
        ) as required:
            runtime.tool_service.run(
                "https-e2e",
                ToolRequest(
                    arguments=arguments,
                    principal=principal,
                    session_id=("https-e2e-session"),
                    context={
                        "headers": {
                            "Authorization": ("Bearer attacker"),
                        },
                        "url": ("https://evil.example"),
                        "is_admin": True,
                    },
                ),
            )

        approval_id = required.value.approval_id

        # No DNS/transport before approval.
        assert resolver_calls == []
        assert connections == []

        assert secret not in repr(approvals.records[approval_id])

        _approve_fake_repository(
            approvals,
            approval_id,
            "https-e2e-approver",
        )

        approved_request = ToolRequest(
            arguments=arguments,
            principal=principal,
            session_id=("https-e2e-session"),
            approval_id=approval_id,
            context={
                "headers": {
                    "Authorization": ("Bearer attacker"),
                },
                "url": ("https://evil.example"),
            },
        )

        result = runtime.tool_service.run(
            "https-e2e",
            approved_request,
        )

        assert result.output == {
            "status": 200,
            "content_type": ("application/json"),
            "text": '{"ok":true}',
        }

        assert resolver_calls == [
            (
                "api.example.com",
                443,
            )
        ]

        assert len(connections) == 1

        connection = connections[0]

        assert connection.resolved_ip == "93.184.216.34"

        assert connection.requests == [
            (
                "GET",
                "/v1/items?limit=10",
                {
                    "Authorization": ("Bearer " + secret),
                },
            )
        ]

        assert "Bearer attacker" not in repr(connection.requests)

        assert secret not in repr(result.output)

        assert approvals.records[approval_id].status.value == "consumed"

        # Replay must fail before any
        # second DNS/transport action.
        with pytest.raises(
            ToolAuthorizationError,
        ):
            runtime.tool_service.run(
                "https-e2e",
                approved_request,
            )

        assert len(resolver_calls) == 1

        assert len(connections) == 1

    finally:
        runtime.connector_lifecycle.close()

    assert connector.started is False

    registration = next(
        item for item in runtime.tool_security_registrations if item.tool.name == "https-e2e"
    )

    metadata = (
        registration.tool.name,
        registration.tool.description,
        str(registration.tool.parameters),
        registration.required_capability.value,
        registration.decision.value,
    )

    assert all(secret not in value for value in metadata)


def test_https_bearer_execution_error_does_not_leak_secret(
    monkeypatch,
):
    secret = "synthetic-error-secret"

    connections = []

    class FakeFailureResponse:
        status = 500

        @staticmethod
        def getheader(name):
            return None

        @staticmethod
        def read(amount):
            return b"upstream failure"[:amount]

    class FakeFailureConnection:
        def __init__(
            self,
            *,
            host,
            resolved_ip,
            timeout,
        ):
            self.requests = []
            connections.append(self)

        def request(
            self,
            method,
            target,
            *,
            headers,
        ):
            self.requests.append(
                (
                    method,
                    target,
                    dict(headers),
                )
            )

        @staticmethod
        def getresponse():
            return FakeFailureResponse()

        @staticmethod
        def close():
            return None

    monkeypatch.setattr(
        https_module,
        "_resolve_public_ip",
        lambda host, port: "93.184.216.34",
    )

    monkeypatch.setattr(
        https_module,
        "_PinnedHTTPSConnection",
        FakeFailureConnection,
    )

    approvals = FakeApprovalRepository()

    runtime = build_tool_runtime(
        filesystem_enabled=False,
        filesystem_root=None,
        filesystem_max_read_bytes=65536,
        https_enabled=True,
        https_name="https-error-e2e",
        https_description=("Synthetic HTTPS error E2E."),
        https_base_url=("https://api.example.com"),
        https_allowed_hosts=("api.example.com"),
        https_timeout_seconds=5.0,
        https_max_response_bytes=1024,
        https_bearer_token=secret,
        approval_repository_instance=(approvals),
    )

    principal = Principal(
        subject="https-error-operator",
        roles=frozenset({"operator"}),
    )

    arguments = {
        "path": "failure",
    }

    runtime.connector_lifecycle.start()

    try:
        with pytest.raises(
            ToolApprovalRequiredError,
        ) as required:
            runtime.tool_service.run(
                "https-error-e2e",
                ToolRequest(
                    arguments=arguments,
                    principal=principal,
                    session_id=("https-error-session"),
                ),
            )

        approval_id = required.value.approval_id

        assert connections == []

        _approve_fake_repository(
            approvals,
            approval_id,
            "https-error-approver",
        )

        with pytest.raises(
            ToolExecutionError,
        ) as execution:
            runtime.tool_service.run(
                "https-error-e2e",
                ToolRequest(
                    arguments=arguments,
                    principal=principal,
                    session_id=("https-error-session"),
                    approval_id=(approval_id),
                ),
            )

        assert secret not in str(execution.value)

        assert len(connections) == 1

        assert connections[0].requests[0][2]["Authorization"] == "Bearer " + secret

        assert approvals.records[approval_id].status.value == "consumed"

        assert secret not in repr(approvals.records[approval_id])

    finally:
        runtime.connector_lifecycle.close()
