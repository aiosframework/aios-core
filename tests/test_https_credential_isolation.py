import pytest
from pydantic import SecretStr

import src.tools.runtime as runtime_module
from src.connectors.https_api import (
    HttpsApiConnector,
)
from src.core.settings import Settings
from src.tools.runtime import (
    ToolRuntimeConfigurationError,
)


def runtime_kwargs():
    return {
        "filesystem_enabled": False,
        "filesystem_root": None,
        "filesystem_max_read_bytes": 65536,
        "https_enabled": True,
        "https_name": "credential-test",
        "https_description": ("Credential isolation test."),
        "https_base_url": ("https://api.example.com/v1"),
        "https_allowed_hosts": ("api.example.com"),
        "https_timeout_seconds": 5.0,
        "https_max_response_bytes": (1048576),
        "approval_repository_instance": (None),
    }


def capture_constructor(
    monkeypatch,
):
    captured = {}

    original = runtime_module.HttpsApiConnector

    def factory(
        **kwargs,
    ):
        captured.update(kwargs)

        return original(**kwargs)

    monkeypatch.setattr(
        runtime_module,
        "HttpsApiConnector",
        factory,
    )

    return captured


def test_https_bearer_setting_is_secret_typed():
    field = Settings.model_fields["HTTPS_CONNECTOR_BEARER_TOKEN"]

    annotation = field.annotation

    assert (
        SecretStr
        in getattr(
            annotation,
            "__args__",
            (),
        )
        or annotation is SecretStr
    )


def test_runtime_injects_bearer_header_server_side(
    monkeypatch,
):
    captured = capture_constructor(monkeypatch)

    kwargs = runtime_kwargs()

    runtime_module.build_tool_runtime(
        **kwargs,
        https_bearer_token=("synthetic-token"),
    )

    assert captured["server_headers"] == {
        "Authorization": ("Bearer synthetic-token"),
    }


@pytest.mark.parametrize(
    "token",
    [
        None,
        "",
        "   ",
    ],
)
def test_missing_or_blank_bearer_token_means_no_auth_header(
    monkeypatch,
    token,
):
    captured = capture_constructor(monkeypatch)

    runtime_module.build_tool_runtime(
        **runtime_kwargs(),
        https_bearer_token=token,
    )

    assert captured["server_headers"] == {}


def test_non_string_bearer_token_fails_closed():
    with pytest.raises(
        ToolRuntimeConfigurationError,
        match="bearer token",
    ):
        runtime_module.build_tool_runtime(
            **runtime_kwargs(),
            https_bearer_token=123,
        )


def test_bearer_token_does_not_enter_tool_metadata(
    monkeypatch,
):
    secret = "synthetic-secret-value"

    runtime = runtime_module.build_tool_runtime(
        **runtime_kwargs(),
        https_bearer_token=secret,
    )

    registration = next(
        item for item in runtime.tool_security_registrations if item.tool.name == "credential-test"
    )

    values = (
        registration.tool.name,
        registration.tool.description,
        str(registration.tool.parameters),
        registration.decision.value,
        registration.required_capability.value,
    )

    assert all(secret not in value for value in values)


def test_bearer_token_is_not_a_client_request_field():
    from src.core.models import (
        AgentRunRequest,
        ChatRequest,
    )

    for model in (
        AgentRunRequest,
        ChatRequest,
    ):
        fields = set(model.model_fields)

        for forbidden in (
            "https_bearer_token",
            "bearer_token",
            "authorization",
            "headers",
        ):
            assert forbidden not in fields


def test_hardened_connector_still_rejects_client_headers():
    connector = HttpsApiConnector(
        name="credential-test",
        description=("Credential isolation test."),
        base_url=("https://api.example.com"),
        allowed_hosts=("api.example.com",),
        server_headers={
            "Authorization": ("Bearer synthetic"),
        },
    )

    assert not hasattr(
        connector,
        "server_headers",
    )
