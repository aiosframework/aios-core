import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.connectors.base import (
    ConnectorExecutionError,
    ConnectorRequest,
    ConnectorResult,
)
from src.connectors.tool_adapter import (
    ConnectorToolConfig,
    build_connector_tool_registration,
)
from src.security.authorization import (
    Capability,
)
from src.tools.base import (
    ToolCategory,
    ToolRiskLevel,
)
from src.tools.policy import (
    ToolPolicyDecision,
)
from src.tools.security_contract import (
    ToolSecurityRegistration,
)


class FilesystemConnectorConfigurationError(ValueError):
    pass


class LocalFilesystemConnector:
    @property
    def name(self) -> str:
        return "local-filesystem"

    @property
    def description(self) -> str:
        return "Provides bounded read-only access to a server-controlled local filesystem sandbox."

    def __init__(
        self,
        root: str | Path,
        *,
        max_read_bytes: int = 65536,
    ):
        if (
            isinstance(
                max_read_bytes,
                bool,
            )
            or not isinstance(
                max_read_bytes,
                int,
            )
            or max_read_bytes <= 0
        ):
            raise (
                FilesystemConnectorConfigurationError("max_read_bytes must be a positive integer.")
            )

        for flag_name in (
            "O_DIRECTORY",
            "O_NOFOLLOW",
        ):
            if not hasattr(
                os,
                flag_name,
            ):
                raise (
                    FilesystemConnectorConfigurationError(
                        "secure filesystem descriptor flags are unavailable."
                    )
                )

        try:
            resolved = Path(root).expanduser().resolve(strict=True)
        except (
            OSError,
            RuntimeError,
        ) as exc:
            raise (
                FilesystemConnectorConfigurationError("filesystem sandbox root is unavailable.")
            ) from exc

        if not resolved.is_dir():
            raise (
                FilesystemConnectorConfigurationError(
                    "filesystem sandbox root must be a directory."
                )
            )

        self._root = resolved
        self._max_read_bytes = max_read_bytes
        self._started = False

    @property
    def root(self) -> Path:
        return self._root

    @property
    def max_read_bytes(self) -> int:
        return self._max_read_bytes

    @property
    def started(self) -> bool:
        return self._started

    @staticmethod
    def _root_flags() -> int:
        return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def start(self) -> None:
        try:
            descriptor = os.open(
                self._root,
                self._root_flags(),
            )
        except OSError as exc:
            raise ConnectorExecutionError("filesystem sandbox root is not accessible.") from exc

        os.close(descriptor)

        self._started = True

    def close(self) -> None:
        self._started = False

    @staticmethod
    def _normalize_path(
        value: object,
    ) -> tuple[
        tuple[str, ...],
        str,
    ]:
        if value is None:
            value = "."

        if not isinstance(
            value,
            str,
        ):
            raise ConnectorExecutionError("filesystem path must be a string.")

        if "\x00" in value:
            raise ConnectorExecutionError("filesystem path is invalid.")

        path = Path(value)

        if path.is_absolute():
            raise ConnectorExecutionError("absolute filesystem paths are not allowed.")

        parts = tuple(
            part
            for part in path.parts
            if part
            not in {
                "",
                ".",
            }
        )

        if ".." in parts:
            raise ConnectorExecutionError("filesystem path traversal is not allowed.")

        display = "." if not parts else "/".join(parts)

        return parts, display

    @contextmanager
    def _open_target(
        self,
        path: object,
    ) -> Iterator[
        tuple[
            int,
            str,
        ]
    ]:
        if not self._started:
            raise ConnectorExecutionError("filesystem connector is not started.")

        parts, display = self._normalize_path(path)

        descriptors: list[int] = []

        try:
            root_descriptor = os.open(
                self._root,
                self._root_flags(),
            )

            descriptors.append(root_descriptor)

            current = root_descriptor

            for index, part in enumerate(parts):
                flags = os.O_RDONLY | os.O_NOFOLLOW

                if index < len(parts) - 1:
                    flags |= os.O_DIRECTORY

                descriptor = os.open(
                    part,
                    flags,
                    dir_fd=current,
                )

                descriptors.append(descriptor)

                current = descriptor

            yield current, display

        except OSError as exc:
            raise ConnectorExecutionError("filesystem path is not accessible.") from exc

        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    def _read_text(
        self,
        descriptor: int,
    ) -> str:
        info = os.fstat(descriptor)

        if not stat.S_ISREG(info.st_mode):
            raise ConnectorExecutionError("filesystem read target must be a regular file.")

        os.lseek(
            descriptor,
            0,
            os.SEEK_SET,
        )

        maximum = self._max_read_bytes

        chunks: list[bytes] = []
        total = 0

        while total <= maximum:
            remaining = maximum + 1 - total

            chunk = os.read(
                descriptor,
                min(
                    65536,
                    remaining,
                ),
            )

            if not chunk:
                break

            chunks.append(chunk)
            total += len(chunk)

        if total > maximum:
            raise ConnectorExecutionError("filesystem text file exceeds the configured read limit.")

        payload = b"".join(chunks)

        try:
            return payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ConnectorExecutionError("filesystem text file must be valid UTF-8.") from exc

    def invoke(
        self,
        request: ConnectorRequest,
    ) -> ConnectorResult:
        arguments = request.arguments

        allowed_keys = {
            "operation",
            "path",
        }

        if set(arguments) - allowed_keys:
            raise ConnectorExecutionError("filesystem request contains unsupported arguments.")

        operation = arguments.get("operation")

        if not isinstance(
            operation,
            str,
        ):
            raise ConnectorExecutionError("filesystem operation must be a string.")

        normalized_operation = operation.strip().lower()

        if normalized_operation not in {
            "list",
            "stat",
            "read_text",
        }:
            raise ConnectorExecutionError("filesystem operation is not supported.")

        path = arguments.get(
            "path",
            ".",
        )

        with self._open_target(path) as (
            descriptor,
            display,
        ):
            info = os.fstat(descriptor)

            if normalized_operation == "list":
                if not stat.S_ISDIR(info.st_mode):
                    raise (ConnectorExecutionError("filesystem list target must be a directory."))

                entries = sorted(os.listdir(descriptor))

                return ConnectorResult(
                    output={
                        "path": display,
                        "entries": entries,
                    }
                )

            if normalized_operation == "stat":
                if stat.S_ISREG(info.st_mode):
                    kind = "file"
                elif stat.S_ISDIR(info.st_mode):
                    kind = "directory"
                else:
                    kind = "other"

                return ConnectorResult(
                    output={
                        "path": display,
                        "type": kind,
                        "size": info.st_size,
                    }
                )

            return ConnectorResult(
                output={
                    "path": display,
                    "text": (self._read_text(descriptor)),
                }
            )


def build_local_filesystem_tool_registration(
    connector: LocalFilesystemConnector,
) -> ToolSecurityRegistration:
    return build_connector_tool_registration(
        connector,
        ConnectorToolConfig(
            name="filesystem",
            description=("Reads text and filesystem metadata inside a configured local sandbox."),
            parameters={
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": [
                            "list",
                            "stat",
                            "read_text",
                        ],
                    },
                    "path": {
                        "type": "string",
                    },
                },
                "required": [
                    "operation",
                ],
                "additionalProperties": (False),
            },
            category=(ToolCategory.FILESYSTEM),
            risk_level=(ToolRiskLevel.HIGH),
            required_capability=(Capability.TOOL_FILESYSTEM),
            decision=(ToolPolicyDecision.APPROVAL_REQUIRED),
        ),
    )
