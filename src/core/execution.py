from dataclasses import (
    dataclass,
    field,
)
from uuid import UUID, uuid4


class ExecutionContextError(ValueError):
    pass


def _normalize_execution_id(
    value: str,
) -> str:
    if (
        not isinstance(
            value,
            str,
        )
        or not value.strip()
    ):
        raise ExecutionContextError("Execution identifier is invalid.")

    try:
        parsed = UUID(value.strip())
    except ValueError as exc:
        raise ExecutionContextError("Execution identifier is invalid.") from exc

    return str(parsed)


def _new_execution_id() -> str:
    return str(uuid4())


@dataclass(slots=True)
class ExecutionContext:
    execution_id: str = field(
        default_factory=(_new_execution_id),
        repr=False,
    )

    def __post_init__(
        self,
    ) -> None:
        self.execution_id = _normalize_execution_id(self.execution_id)

    def adopt_persisted(
        self,
        execution_id: str,
    ) -> None:
        self.execution_id = _normalize_execution_id(execution_id)
