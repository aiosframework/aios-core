import pytest
from fastapi.testclient import (
    TestClient,
)

from src.api.main import (
    app,
    connector_lifecycle,
)
from src.connectors.filesystem import (
    LocalFilesystemConnector,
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
    ToolPolicyInput,
)
from src.tools.runtime import (
    ToolRuntimeConfigurationError,
    build_tool_runtime,
)
from src.tools.service import (
    ToolApprovalRequiredError,
)

OPERATOR = Principal(
    subject="filesystem-runtime-operator",
    roles=frozenset({"operator"}),
)


def build(
    *,
    enabled,
    root=None,
    maximum=65536,
):
    return build_tool_runtime(
        filesystem_enabled=enabled,
        filesystem_root=root,
        filesystem_max_read_bytes=(maximum),
        approval_repository_instance=None,
    )


def test_disabled_filesystem_runtime_is_unchanged():
    runtime = build(
        enabled=False,
        root=None,
    )

    assert runtime.connector_registry.names() == []

    assert runtime.tool_security_contract.registry.names() == ["calculator"]


@pytest.mark.parametrize(
    "root",
    [
        None,
        "",
        "   ",
    ],
)
def test_enabled_filesystem_requires_server_root(
    root,
):
    with pytest.raises(
        ToolRuntimeConfigurationError,
        match="root is required",
    ):
        build(
            enabled=True,
            root=root,
        )


def test_enabled_filesystem_rejects_invalid_root(
    tmp_path,
):
    missing = tmp_path / "missing"

    with pytest.raises(
        ToolRuntimeConfigurationError,
        match="configuration is invalid",
    ):
        build(
            enabled=True,
            root=str(missing),
        )


def test_enabled_filesystem_is_registered_atomically(
    tmp_path,
):
    root = tmp_path / "sandbox"

    root.mkdir()

    runtime = build(
        enabled=True,
        root=str(root),
    )

    assert runtime.connector_registry.names() == ["local-filesystem"]

    assert runtime.tool_security_contract.registry.names() == [
        "calculator",
        "filesystem",
    ]

    connector = runtime.connector_registry.get("local-filesystem")

    assert isinstance(
        connector,
        LocalFilesystemConnector,
    )

    assert connector.root == root.resolve()


def test_enabled_filesystem_keeps_security_contract(
    tmp_path,
):
    root = tmp_path / "sandbox"

    root.mkdir()

    runtime = build(
        enabled=True,
        root=str(root),
    )

    tool = runtime.tool_security_contract.registry.get("filesystem")

    assert tool.category is ToolCategory.FILESYSTEM

    assert tool.risk_level is ToolRiskLevel.HIGH

    registrations = {
        registration.tool.name: (registration)
        for registration in runtime.tool_security_registrations
    }

    filesystem = registrations["filesystem"]

    assert filesystem.required_capability is Capability.TOOL_FILESYSTEM

    assert filesystem.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)

    policy_result = runtime.tool_security_contract.policy.evaluate(
        ToolPolicyInput(
            name="filesystem",
            category=(ToolCategory.FILESYSTEM),
            risk_level=(ToolRiskLevel.HIGH),
            principal=OPERATOR,
        )
    )

    assert policy_result.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)


def test_filesystem_lifecycle_and_preapproval_execution(
    tmp_path,
):
    root = tmp_path / "sandbox"

    root.mkdir()

    (root / "safe.txt").write_text(
        "safe",
        encoding="utf-8",
    )

    runtime = build(
        enabled=True,
        root=str(root),
    )

    connector = runtime.connector_registry.get("local-filesystem")

    assert connector.started is False

    runtime.connector_lifecycle.start()

    try:
        assert connector.started is True

        with pytest.raises(
            ToolApprovalRequiredError,
        ):
            runtime.tool_service.run(
                "filesystem",
                ToolRequest(
                    arguments={
                        "operation": ("read_text"),
                        "path": "safe.txt",
                    },
                    principal=OPERATOR,
                    context={
                        "filesystem_root": "/",
                        "is_admin": True,
                    },
                ),
            )
    finally:
        runtime.connector_lifecycle.close()

    assert connector.started is False


def test_fastapi_lifespan_controls_connector_lifecycle(
    monkeypatch,
):
    events = []

    monkeypatch.setattr(
        connector_lifecycle,
        "start",
        lambda: events.append("start"),
    )

    monkeypatch.setattr(
        connector_lifecycle,
        "close",
        lambda: events.append("close"),
    )

    with TestClient(app):
        assert events == ["start"]

    assert events == [
        "start",
        "close",
    ]
