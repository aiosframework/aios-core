from collections.abc import Sequence
from typing import Protocol


class IngestionStore(Protocol):
    def ensure_collection(self) -> None: ...

    def upsert_chunk(
        self,
        *,
        vector: Sequence[float],
        owner_subject: str,
        source_key: str,
        text: str,
    ) -> str: ...


class IngestionValidationError(ValueError):
    pass


class IngestionSchemaError(RuntimeError):
    pass


class IngestionStoreError(RuntimeError):
    pass
