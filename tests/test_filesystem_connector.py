from pathlib import Path

import pytest

from src.connectors.base import (
    ConnectorExecutionError,
    ConnectorRequest,
)
from src.connectors.filesystem import (
    FilesystemConnectorConfigurationError,
    LocalFilesystemConnector,
    build_local_filesystem_tool_registration,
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

OPERATOR = Principal(
    subject="filesystem-operator",
    roles=frozenset({"operator"}),
)


def started_connector(
    root: Path,
    *,
    max_read_bytes=65536,
):
    connector = LocalFilesystemConnector(
        root,
        max_read_bytes=(max_read_bytes),
    )

    connector.start()

    return connector


def invoke(
    connector,
    operation,
    path=".",
):
    return connector.invoke(
        ConnectorRequest(
            arguments={
                "operation": operation,
                "path": path,
            }
        )
    )


def test_filesystem_list_stat_and_read_text(
    tmp_path,
):
    root = tmp_path / "sandbox"
    docs = root / "docs"

    docs.mkdir(parents=True)

    text_file = docs / "hello.txt"

    text_file.write_text(
        "hello AIOS",
        encoding="utf-8",
    )

    connector = started_connector(root)

    try:
        listed = invoke(
            connector,
            "list",
            "docs",
        )

        assert listed.output == {
            "path": "docs",
            "entries": ["hello.txt"],
        }

        metadata = invoke(
            connector,
            "stat",
            "docs/hello.txt",
        )

        assert metadata.output["path"] == "docs/hello.txt"

        assert metadata.output["type"] == "file"

        content = invoke(
            connector,
            "read_text",
            "docs/hello.txt",
        )

        assert content.output == {
            "path": ("docs/hello.txt"),
            "text": "hello AIOS",
        }

    finally:
        connector.close()


def test_filesystem_requires_lifecycle_start(
    tmp_path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    connector = LocalFilesystemConnector(root)

    with pytest.raises(
        ConnectorExecutionError,
        match="not started",
    ):
        invoke(
            connector,
            "list",
        )


@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "/tmp",
    ],
)
def test_absolute_paths_are_denied(
    tmp_path,
    path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    connector = started_connector(root)

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="absolute",
        ):
            invoke(
                connector,
                "read_text",
                path,
            )
    finally:
        connector.close()


@pytest.mark.parametrize(
    "path",
    [
        "..",
        "../outside.txt",
        "docs/../../outside.txt",
    ],
)
def test_path_traversal_is_denied(
    tmp_path,
    path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    connector = started_connector(root)

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="traversal",
        ):
            invoke(
                connector,
                "read_text",
                path,
            )
    finally:
        connector.close()


def test_symlink_access_is_denied(
    tmp_path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    outside = tmp_path / "outside.txt"

    outside.write_text(
        "outside sandbox",
        encoding="utf-8",
    )

    link = root / "escape"
    link.symlink_to(outside)

    connector = started_connector(root)

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="not accessible",
        ):
            invoke(
                connector,
                "read_text",
                "escape",
            )
    finally:
        connector.close()


def test_symlink_directory_access_is_denied(
    tmp_path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    outside = tmp_path / "outside"

    outside.mkdir()

    (outside / "secret.txt").write_text(
        "outside",
        encoding="utf-8",
    )

    (root / "linked").symlink_to(
        outside,
        target_is_directory=True,
    )

    connector = started_connector(root)

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="not accessible",
        ):
            invoke(
                connector,
                "read_text",
                "linked/secret.txt",
            )
    finally:
        connector.close()


def test_read_limit_is_server_controlled(
    tmp_path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    (root / "large.txt").write_text(
        "123456789",
        encoding="utf-8",
    )

    connector = started_connector(
        root,
        max_read_bytes=8,
    )

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="read limit",
        ):
            invoke(
                connector,
                "read_text",
                "large.txt",
            )
    finally:
        connector.close()


def test_invalid_utf8_is_denied(
    tmp_path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    (root / "binary.dat").write_bytes(b"\xff\xfe\xfd")

    connector = started_connector(root)

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="UTF-8",
        ):
            invoke(
                connector,
                "read_text",
                "binary.dat",
            )
    finally:
        connector.close()


def test_unsupported_arguments_fail_closed(
    tmp_path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    connector = started_connector(root)

    try:
        with pytest.raises(
            ConnectorExecutionError,
            match="unsupported arguments",
        ):
            connector.invoke(
                ConnectorRequest(
                    arguments={
                        "operation": "list",
                        "path": ".",
                        "root": "/",
                    }
                )
            )
    finally:
        connector.close()


def test_invalid_connector_configuration_is_denied(
    tmp_path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    with pytest.raises(
        FilesystemConnectorConfigurationError,
    ):
        LocalFilesystemConnector(
            root,
            max_read_bytes=0,
        )


def test_filesystem_registration_is_high_risk_and_explicit_approval(
    tmp_path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    connector = LocalFilesystemConnector(root)

    registration = build_local_filesystem_tool_registration(connector)

    assert registration.tool.category is ToolCategory.FILESYSTEM

    assert registration.tool.risk_level is ToolRiskLevel.HIGH

    assert registration.required_capability is Capability.TOOL_FILESYSTEM

    assert registration.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)

    contract = build_tool_security_contract(
        [
            registration,
        ]
    )

    result = contract.policy.evaluate(
        ToolPolicyInput(
            name="filesystem",
            category=(ToolCategory.FILESYSTEM),
            risk_level=(ToolRiskLevel.HIGH),
            principal=OPERATOR,
        )
    )

    assert result.decision is (ToolPolicyDecision.APPROVAL_REQUIRED)

    assert result.source is ToolPolicyDecisionSource.TOOL


def test_filesystem_tool_cannot_execute_before_approval(
    tmp_path,
):
    root = tmp_path / "sandbox"
    root.mkdir()

    (root / "secret.txt").write_text(
        "sandbox-only",
        encoding="utf-8",
    )

    connector = LocalFilesystemConnector(root)

    connector.start()

    registration = build_local_filesystem_tool_registration(connector)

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
                "filesystem",
                ToolRequest(
                    arguments={
                        "operation": ("read_text"),
                        "path": ("secret.txt"),
                    },
                    principal=OPERATOR,
                    context={
                        "is_admin": True,
                        "approval": True,
                        "filesystem_root": "/",
                    },
                ),
            )
    finally:
        connector.close()
