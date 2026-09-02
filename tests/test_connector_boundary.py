from typing import ClassVar

import pytest

from src.connectors.base import (
    ConnectorExecutionError,
    ConnectorRequest,
    ConnectorResult,
)
from src.connectors.lifecycle import (
    ConnectorLifecycleError,
    ConnectorLifecycleManager,
)
from src.connectors.registry import (
    ConnectorRegistry,
    ConnectorRegistryError,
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
    ToolError,
    ToolRequest,
    ToolRiskLevel,
)
from src.tools.policy import (
    ToolPolicyDecision,
    ToolPolicyDecisionSource,
    ToolPolicyInput,
)
from src.tools.security_contract import (
    build_tool_security_contract,
)


class SyntheticConnector:
    name = "synthetic"
    description = "Synthetic connector."

    def __init__(
        self,
        events=None,
    ):
        self.requests = []
        self.events = [] if events is None else events

    def start(self):
        self.events.append("start:synthetic")

    def close(self):
        self.events.append("close:synthetic")

    def invoke(
        self,
        request,
    ):
        self.requests.append(request)

        return ConnectorResult(output="ok")


class SecondConnector(SyntheticConnector):
    name = "second"
    description = "Second synthetic connector."

    def start(self):
        self.events.append("start:second")

    def close(self):
        self.events.append("close:second")


class FailingStartConnector(SyntheticConnector):
    name = "z-failing"
    description = "Failing startup connector."

    def start(self):
        self.events.append("start:z-failing")

        raise ConnectorExecutionError("startup failed")


class FailingInvokeConnector(SyntheticConnector):
    name = "failing-invoke"

    def invoke(
        self,
        request,
    ):
        raise ConnectorExecutionError("connector operation failed")


class InvalidResultConnector(SyntheticConnector):
    name = "invalid-result"

    def invoke(
        self,
        request,
    ):
        return "invalid"


OPERATOR = Principal(
    subject="connector-operator",
    roles=frozenset({"operator"}),
)


def config(
    *,
    name="synthetic-tool",
    category=ToolCategory.EXTERNAL_IO,
    risk_level=ToolRiskLevel.MEDIUM,
    capability=(Capability.TOOL_EXTERNAL_IO),
    decision=ToolPolicyDecision.ALLOW,
):
    return ConnectorToolConfig(
        name=name,
        description=("Synthetic connector tool."),
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": (False),
        },
        category=category,
        risk_level=risk_level,
        required_capability=(capability),
        decision=decision,
    )


def test_registry_registers_connector():
    registry = ConnectorRegistry()
    connector = SyntheticConnector()

    registry.register(connector)

    assert registry.names() == ["synthetic"]

    assert registry.get(" SYNTHETIC ") is connector


def test_registry_rejects_duplicate_connector():
    registry = ConnectorRegistry()

    registry.register(SyntheticConnector())

    with pytest.raises(
        ConnectorRegistryError,
        match="already registered",
    ):
        registry.register(SyntheticConnector())


def test_registry_rejects_unknown_connector():
    registry = ConnectorRegistry()

    with pytest.raises(
        ConnectorRegistryError,
        match="not registered",
    ):
        registry.get("missing")


def test_lifecycle_starts_sorted_and_closes_reverse():
    events = []

    registry = ConnectorRegistry()

    registry.register(SecondConnector(events))

    registry.register(SyntheticConnector(events))

    lifecycle = ConnectorLifecycleManager(registry)

    lifecycle.start()

    assert lifecycle.started is True

    assert events == [
        "start:second",
        "start:synthetic",
    ]

    lifecycle.close()

    assert lifecycle.started is False

    assert events == [
        "start:second",
        "start:synthetic",
        "close:synthetic",
        "close:second",
    ]


def test_lifecycle_rolls_back_started_connectors():
    events = []

    registry = ConnectorRegistry()

    registry.register(SyntheticConnector(events))

    registry.register(FailingStartConnector(events))

    lifecycle = ConnectorLifecycleManager(registry)

    with pytest.raises(
        ConnectorLifecycleError,
        match="startup failed",
    ):
        lifecycle.start()

    assert lifecycle.started is False

    assert events == [
        "start:synthetic",
        "start:z-failing",
        "close:synthetic",
    ]


def test_tool_adapter_forwards_only_arguments():
    connector = SyntheticConnector()

    registration = build_connector_tool_registration(
        connector,
        config(
            risk_level=(ToolRiskLevel.LOW),
            category=(ToolCategory.COMPUTE),
            capability=(Capability.TOOL_COMPUTE),
        ),
    )

    result = registration.tool.run(
        ToolRequest(
            arguments={
                "value": 42,
            },
            principal=OPERATOR,
            session_id="session-1",
            approval_id=("approval-1"),
            context={
                "is_admin": True,
                "secret": "hidden",
            },
        )
    )

    assert result.output == "ok"

    assert len(connector.requests) == 1

    request = connector.requests[0]

    assert isinstance(
        request,
        ConnectorRequest,
    )

    assert request.arguments == {
        "value": 42,
    }

    for forbidden in (
        "principal",
        "session_id",
        "approval_id",
        "context",
    ):
        assert not hasattr(
            request,
            forbidden,
        )


def test_connector_error_maps_to_tool_error():
    registration = build_connector_tool_registration(
        FailingInvokeConnector(),
        config(
            name="failing-tool",
            risk_level=(ToolRiskLevel.LOW),
            category=(ToolCategory.COMPUTE),
            capability=(Capability.TOOL_COMPUTE),
        ),
    )

    with pytest.raises(
        ToolError,
        match=("connector operation failed"),
    ):
        registration.tool.run(ToolRequest())


def test_invalid_connector_result_fails_closed():
    registration = build_connector_tool_registration(
        InvalidResultConnector(),
        config(
            name="invalid-tool",
            risk_level=(ToolRiskLevel.LOW),
            category=(ToolCategory.COMPUTE),
            capability=(Capability.TOOL_COMPUTE),
        ),
    )

    with pytest.raises(
        ToolError,
        match="invalid result",
    ):
        registration.tool.run(ToolRequest())


def test_connector_registration_uses_existing_security_contract():
    registration = build_connector_tool_registration(
        SyntheticConnector(),
        config(),
    )

    assert registration.required_capability is Capability.TOOL_EXTERNAL_IO

    assert registration.decision is ToolPolicyDecision.ALLOW

    contract = build_tool_security_contract(
        [
            registration,
        ]
    )

    result = contract.policy.evaluate(
        ToolPolicyInput(
            name="synthetic-tool",
            category=(ToolCategory.EXTERNAL_IO),
            risk_level=(ToolRiskLevel.MEDIUM),
            principal=OPERATOR,
        )
    )

    assert result.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)

    assert result.source is ToolPolicyDecisionSource.RISK


def test_connector_boundary_has_no_runtime_authority_fields():
    fields = set(ConnectorRequest.__dataclass_fields__)

    assert fields == {"arguments"}


class MetadataShape:
    schema: ClassVar[dict[str, object]] = {}


def test_connector_tool_configuration_is_explicit():
    value = config()

    assert value.category is ToolCategory.EXTERNAL_IO

    assert value.risk_level is ToolRiskLevel.MEDIUM

    assert value.required_capability is Capability.TOOL_EXTERNAL_IO

    assert value.decision is ToolPolicyDecision.ALLOW


class ProgrammingErrorConnector(SyntheticConnector):
    name = "programming-error"
    description = "Programming error connector."

    def start(self):
        raise RuntimeError("programming bug")


def test_lifecycle_does_not_hide_programming_errors():
    registry = ConnectorRegistry()

    registry.register(ProgrammingErrorConnector())

    lifecycle = ConnectorLifecycleManager(registry)

    with pytest.raises(
        RuntimeError,
        match="programming bug",
    ):
        lifecycle.start()

    assert lifecycle.started is False
