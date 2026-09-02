import socket
from typing import ClassVar

import pytest

import src.connectors.https_api as https_module
from src.connectors.base import (
    ConnectorExecutionError,
    ConnectorRequest,
)
from src.connectors.https_api import (
    HttpsApiConnector,
    HttpsApiConnectorConfigurationError,
    build_https_api_tool_registration,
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
    ToolPolicyDecisionSource,
    ToolPolicyInput,
)
from src.tools.security_contract import (
    build_tool_security_contract,
)
from src.tools.service import (
    ToolApprovalRequiredError,
    ToolService,
)

PUBLIC_IP = "93.184.216.34"

OPERATOR = Principal(
    subject="https-operator",
    roles=frozenset({"operator"}),
)


class FakeResponse:
    def __init__(
        self,
        *,
        status=200,
        body=b'{"ok":true}',
        headers=None,
    ):
        self.status = status
        self._body = body
        self._headers = {} if headers is None else dict(headers)

    def getheader(
        self,
        name,
    ):
        return self._headers.get(name)

    def read(
        self,
        amount,
    ):
        return self._body[:amount]


class FakeConnection:
    instances: ClassVar[list[object]] = []
    response = FakeResponse()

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

        type(self).instances.append(self)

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
                headers,
            )
        )

    def getresponse(self):
        return type(self).response

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def reset_fake_connection():
    FakeConnection.instances = []
    FakeConnection.response = FakeResponse()


def public_dns(
    monkeypatch,
    *,
    addresses=None,
):
    if addresses is None:
        addresses = [PUBLIC_IP]

    results = [
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            "",
            (
                address,
                443,
            ),
        )
        for address in addresses
    ]

    monkeypatch.setattr(
        https_module.socket,
        "getaddrinfo",
        lambda *args, **kwargs: results,
    )


def fake_transport(
    monkeypatch,
):
    monkeypatch.setattr(
        https_module,
        "_PinnedHTTPSConnection",
        FakeConnection,
    )


def connector(
    *,
    base_url=("https://api.example.com/v1"),
    allowed_hosts=("api.example.com",),
    headers=None,
    timeout=5.0,
    maximum=1024,
):
    return HttpsApiConnector(
        name="example-api",
        description=("Synthetic example API."),
        base_url=base_url,
        allowed_hosts=(allowed_hosts),
        server_headers=headers,
        timeout_seconds=timeout,
        max_response_bytes=(maximum),
    )


@pytest.mark.parametrize(
    "base_url",
    [
        "http://api.example.com",
        "ftp://api.example.com",
    ],
)
def test_non_https_base_url_is_denied(
    base_url,
):
    with pytest.raises(
        HttpsApiConnectorConfigurationError,
        match="https URL",
    ):
        connector(base_url=base_url)


def test_base_url_credentials_are_denied():
    with pytest.raises(
        HttpsApiConnectorConfigurationError,
        match="credentials",
    ):
        connector(base_url=("https://user:pass@api.example.com/v1"))


def test_non_443_port_is_denied():
    with pytest.raises(
        HttpsApiConnectorConfigurationError,
        match="port 443",
    ):
        connector(base_url=("https://api.example.com:8443"))


def test_ip_literal_base_url_is_denied():
    with pytest.raises(
        HttpsApiConnectorConfigurationError,
        match="IP literals",
    ):
        connector(
            base_url=("https://93.184.216.34"),
            allowed_hosts=("93.184.216.34",),
        )


def test_base_host_must_be_server_allowlisted():
    with pytest.raises(
        HttpsApiConnectorConfigurationError,
        match="allowlist",
    ):
        connector(allowed_hosts=("other.example.com",))


@pytest.mark.parametrize(
    "path",
    [
        "https://evil.example/x",
        "//evil.example/x",
        "../admin",
        "%2e%2e/admin",
        "safe\\..\\admin",
    ],
)
def test_request_path_cannot_change_authority_or_traverse(
    path,
):
    value = connector()
    value.start()

    try:
        with pytest.raises(ConnectorExecutionError):
            value.invoke(
                ConnectorRequest(
                    arguments={
                        "path": path,
                    }
                )
            )
    finally:
        value.close()


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.1",
        "169.254.169.254",
        "192.168.1.10",
        "::1",
        "fc00::1",
        "fe80::1",
    ],
)
def test_non_public_dns_target_is_denied(
    monkeypatch,
    address,
):
    public_dns(
        monkeypatch,
        addresses=[address],
    )

    value = connector()
    value.start()

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="non-public",
        ):
            value.invoke(ConnectorRequest())
    finally:
        value.close()


def test_mixed_public_private_dns_is_denied(
    monkeypatch,
):
    public_dns(
        monkeypatch,
        addresses=[
            PUBLIC_IP,
            "127.0.0.1",
        ],
    )

    value = connector()
    value.start()

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="non-public",
        ):
            value.invoke(ConnectorRequest())
    finally:
        value.close()


def test_request_is_pinned_to_validated_ip(
    monkeypatch,
):
    public_dns(monkeypatch)
    fake_transport(monkeypatch)

    value = connector(
        headers={
            "Authorization": ("Bearer synthetic-test"),
        }
    )

    value.start()

    try:
        result = value.invoke(
            ConnectorRequest(
                arguments={
                    "path": "items",
                    "query": {
                        "limit": "10",
                    },
                }
            )
        )
    finally:
        value.close()

    assert result.output == {
        "status": 200,
        "content_type": "",
        "text": '{"ok":true}',
    }

    assert len(FakeConnection.instances) == 1

    connection = FakeConnection.instances[0]

    assert connection.host == "api.example.com"

    assert connection.resolved_ip == PUBLIC_IP

    assert connection.requests == [
        (
            "GET",
            "/v1/items?limit=10",
            {
                "Authorization": ("Bearer synthetic-test"),
            },
        )
    ]

    assert connection.closed is True


def test_client_cannot_supply_headers_method_or_host():
    value = connector()
    value.start()

    try:
        for key, item in (
            (
                "headers",
                {
                    "Authorization": ("attacker"),
                },
            ),
            (
                "method",
                "POST",
            ),
            (
                "host",
                "evil.example",
            ),
            (
                "url",
                ("https://evil.example"),
            ),
        ):
            with pytest.raises(
                ConnectorExecutionError,
                match="unsupported",
            ):
                value.invoke(
                    ConnectorRequest(
                        arguments={
                            key: item,
                        }
                    )
                )
    finally:
        value.close()


def test_redirect_is_denied(
    monkeypatch,
):
    public_dns(monkeypatch)
    fake_transport(monkeypatch)

    FakeConnection.response = FakeResponse(
        status=302,
        headers={"Location": ("https://evil.example")},
    )

    value = connector()
    value.start()

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="redirects",
        ):
            value.invoke(ConnectorRequest())
    finally:
        value.close()


def test_declared_large_response_is_denied(
    monkeypatch,
):
    public_dns(monkeypatch)
    fake_transport(monkeypatch)

    FakeConnection.response = FakeResponse(
        headers={"Content-Length": "1025"},
    )

    value = connector(maximum=1024)

    value.start()

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="size limit",
        ):
            value.invoke(ConnectorRequest())
    finally:
        value.close()


def test_actual_large_response_is_denied(
    monkeypatch,
):
    public_dns(monkeypatch)
    fake_transport(monkeypatch)

    FakeConnection.response = FakeResponse(
        body=b"x" * 1025,
    )

    value = connector(maximum=1024)

    value.start()

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="size limit",
        ):
            value.invoke(ConnectorRequest())
    finally:
        value.close()


def test_invalid_utf8_response_is_denied(
    monkeypatch,
):
    public_dns(monkeypatch)
    fake_transport(monkeypatch)

    FakeConnection.response = FakeResponse(
        body=b"\xff\xfe",
    )

    value = connector()
    value.start()

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="UTF-8",
        ):
            value.invoke(ConnectorRequest())
    finally:
        value.close()


def test_connector_requires_lifecycle_start():
    value = connector()

    with pytest.raises(
        ConnectorExecutionError,
        match="not started",
    ):
        value.invoke(ConnectorRequest())


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        31,
        True,
    ],
)
def test_timeout_is_server_bounded(
    timeout,
):
    with pytest.raises(
        HttpsApiConnectorConfigurationError,
        match="timeout",
    ):
        connector(timeout=timeout)


@pytest.mark.parametrize(
    "maximum",
    [
        0,
        -1,
        8 * 1024 * 1024 + 1,
        True,
    ],
)
def test_response_size_is_server_bounded(
    maximum,
):
    with pytest.raises(
        HttpsApiConnectorConfigurationError,
        match="response limit",
    ):
        connector(maximum=maximum)


@pytest.mark.parametrize(
    "header",
    [
        "Host",
        "Content-Length",
        "Connection",
        "Transfer-Encoding",
        "Proxy-Authorization",
    ],
)
def test_transport_control_headers_are_denied(
    header,
):
    with pytest.raises(
        HttpsApiConnectorConfigurationError,
        match="not allowed",
    ):
        connector(
            headers={
                header: "value",
            }
        )


def test_https_registration_is_high_risk_and_requires_approval():
    value = connector()

    registration = build_https_api_tool_registration(value)

    assert registration.tool.category is ToolCategory.EXTERNAL_IO

    assert registration.tool.risk_level is ToolRiskLevel.HIGH

    assert registration.required_capability is Capability.TOOL_EXTERNAL_IO

    assert registration.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)

    contract = build_tool_security_contract(
        [
            registration,
        ]
    )

    result = contract.policy.evaluate(
        ToolPolicyInput(
            name="example-api",
            category=(ToolCategory.EXTERNAL_IO),
            risk_level=(ToolRiskLevel.HIGH),
            principal=OPERATOR,
        )
    )

    assert result.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)

    assert result.source is ToolPolicyDecisionSource.TOOL


def test_tool_service_blocks_https_before_approval(
    monkeypatch,
):
    public_dns(monkeypatch)
    fake_transport(monkeypatch)

    value = connector()
    value.start()

    registration = build_https_api_tool_registration(value)

    contract = build_tool_security_contract(
        [
            registration,
        ]
    )

    service = ToolService(
        contract.registry,
        policy=contract.policy,
    )

    try:
        with pytest.raises(
            ToolApprovalRequiredError,
        ):
            service.run(
                "example-api",
                ToolRequest(
                    arguments={
                        "path": "items",
                    },
                    principal=OPERATOR,
                    context={
                        "url": ("https://evil.example"),
                        "headers": {
                            "Authorization": ("attacker"),
                        },
                        "is_admin": True,
                    },
                ),
            )

        assert FakeConnection.instances == []

    finally:
        value.close()
