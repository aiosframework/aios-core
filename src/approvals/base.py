import json
from collections.abc import Mapping, Sequence
from dataclasses import (
    dataclass,
    field,
)
from datetime import datetime
from enum import Enum
from hashlib import sha256
from math import isfinite
from uuid import uuid4


class ApprovalError(RuntimeError):
    pass


class ApprovalValidationError(ApprovalError):
    pass


class ApprovalRepositoryError(ApprovalError):
    pass


class ApprovalDecisionError(ApprovalError):
    pass


class ApprovalConsumptionError(ApprovalError):
    pass


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    CONSUMED = "consumed"


@dataclass(frozen=True)
class ApprovalRecord:
    approval_id: str
    requester_subject: str
    tool_name: str
    arguments_sha256: str
    session_id: str | None
    status: ApprovalStatus
    decided_by_subject: str | None
    created_at: datetime
    expires_at: datetime
    decided_at: datetime | None
    consumed_at: datetime | None
    execution_id: str = field(default_factory=lambda: str(uuid4()))


def _canonical_json_value(
    value: object,
) -> object:
    if value is None:
        return None

    if isinstance(value, bool):
        return value

    if isinstance(
        value,
        (str, int),
    ):
        return value

    if isinstance(value, float):
        if not isfinite(value):
            raise ApprovalValidationError("tool arguments must contain finite JSON numbers.")

        return value

    if isinstance(value, Mapping):
        normalized = {}

        for key, item in value.items():
            if not isinstance(key, str):
                raise ApprovalValidationError("tool argument object keys must be strings.")

            normalized[key] = _canonical_json_value(item)

        return normalized

    if isinstance(value, Sequence) and not isinstance(
        value,
        (
            str,
            bytes,
            bytearray,
        ),
    ):
        return [_canonical_json_value(item) for item in value]

    raise ApprovalValidationError("tool arguments must be JSON-compatible.")


def fingerprint_tool_arguments(
    arguments: Mapping[str, object],
) -> str:
    if not isinstance(
        arguments,
        Mapping,
    ):
        raise ApprovalValidationError("tool arguments must be a mapping.")

    canonical = _canonical_json_value(arguments)

    try:
        encoded = json.dumps(
            canonical,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (
        TypeError,
        ValueError,
    ) as exc:
        raise ApprovalValidationError("tool arguments could not be canonicalized.") from exc

    return sha256(encoded).hexdigest()


class ApprovalAuditStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    CONSUMED = "consumed"
    EXPIRED = "expired"


@dataclass(frozen=True)
class ApprovalAuditRecord:
    approval_id: str
    requester_subject: str
    tool_name: str
    session_id: str | None
    status: ApprovalAuditStatus
    decided_by_subject: str | None
    created_at: datetime
    expires_at: datetime
    decided_at: datetime | None
    consumed_at: datetime | None
