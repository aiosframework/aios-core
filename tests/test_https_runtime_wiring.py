import pytest

from src.connectors.https_api import (
    HttpsApiConnector,
)
from src.security.authorization import (
    Capability,
)
from src.security.base import Principal
from src.tools.base import (
    ToolCategory,
    ToolRiskLevel,
)
from src.tools.policy import (
    ToolPolicyDecision,
    ToolPolicyInput,
)
from src.tools.runtime import (
    ToolRuntimeConfigurationError,
    build_tool_runtime,
)

OPERATOR = Principal(
    subject="https-runtime-operator",
    roles=frozenset({"operator"}),
)


def build(
    *,
    enabled=False,
    base_url=None,
    allowed_hosts="",
    name="external-api",
    description=("Configured external HTTPS API."),
):
    return build_tool_runtime(
        filesystem_enabled=False,
        filesystem_root=None,
        filesystem_max_read_bytes=65536,
        https_enabled=enabled,
        https_name=name,
        https_description=description,
        https_base_url=base_url,
        https_allowed_hosts=(allowed_hosts),
        https_timeout_seconds=5.0,
        https_max_response_bytes=(1048576),
        approval_repository_instance=None,
    )


def test_https_disabled_preserves_runtime():
    runtime = build()

    assert runtime.connector_registry.names() == []

    assert runtime.tool_security_contract.registry.names() == ["calculator"]


@pytest.mark.parametrize(
    "base_url",
    [
        None,
        "",
        "   ",
    ],
)
def test_enabled_https_requires_server_base_url(
    base_url,
):
    with pytest.raises(
        ToolRuntimeConfigurationError,
        match="base URL",
    ):
        build(
            enabled=True,
            base_url=base_url,
            allowed_hosts=("api.example.com"),
        )


@pytest.mark.parametrize(
    "allowed_hosts",
    [
        "",
        "   ",
        ",,,",
    ],
)
def test_enabled_https_requires_server_allowlist(
    allowed_hosts,
):
    with pytest.raises(
        ToolRuntimeConfigurationError,
        match="allowlist",
    ):
        build(
            enabled=True,
            base_url=("https://api.example.com"),
            allowed_hosts=(allowed_hosts),
        )


def test_enabled_https_reuses_hardened_connector_contract():
    runtime = build(
        enabled=True,
        base_url=("https://api.example.com/v1"),
        allowed_hosts=("api.example.com"),
    )

    assert runtime.connector_registry.names() == ["external-api"]

    assert runtime.tool_security_contract.registry.names() == [
        "calculator",
        "external-api",
    ]

    connector = runtime.connector_registry.get("external-api")

    assert isinstance(
        connector,
        HttpsApiConnector,
    )

    assert connector.host == "api.example.com"

    assert connector.started is False

    registrations = {
        registration.tool.name: (registration)
        for registration in runtime.tool_security_registrations
    }

    https_registration = registrations["external-api"]

    assert https_registration.required_capability is Capability.TOOL_EXTERNAL_IO

    assert https_registration.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)

    tool = https_registration.tool

    assert tool.category is ToolCategory.EXTERNAL_IO

    assert tool.risk_level is ToolRiskLevel.HIGH

    result = runtime.tool_security_contract.policy.evaluate(
        ToolPolicyInput(
            name="external-api",
            category=(ToolCategory.EXTERNAL_IO),
            risk_level=(ToolRiskLevel.HIGH),
            principal=OPERATOR,
        )
    )

    assert result.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)


def test_https_lifecycle_is_owned_by_runtime():
    runtime = build(
        enabled=True,
        base_url=("https://api.example.com"),
        allowed_hosts=("api.example.com"),
    )

    connector = runtime.connector_registry.get("external-api")

    assert connector.started is False

    runtime.connector_lifecycle.start()

    try:
        assert connector.started is True
    finally:
        runtime.connector_lifecycle.close()

    assert connector.started is False


def test_https_allowlist_is_exact_not_suffix_based():
    with pytest.raises(
        ToolRuntimeConfigurationError,
        match="configuration is invalid",
    ):
        build(
            enabled=True,
            base_url=("https://evil.api.example.com"),
            allowed_hosts=("api.example.com"),
        )


def test_https_non_https_target_still_fails_closed():
    with pytest.raises(
        ToolRuntimeConfigurationError,
        match="configuration is invalid",
    ):
        build(
            enabled=True,
            base_url=("http://api.example.com"),
            allowed_hosts=("api.example.com"),
        )


def test_https_client_has_no_runtime_configuration_model():
    from src.core.models import (
        AgentRunRequest,
    )

    fields = set(AgentRunRequest.model_fields)

    for forbidden in (
        "https_enabled",
        "https_base_url",
        "https_allowed_hosts",
        "https_headers",
        "https_timeout_seconds",
    ):
        assert forbidden not in fields
