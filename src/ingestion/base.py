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
        chunk_index: int,
        text: str,
    ) -> str: ...


class IngestionValidationError(ValueError):
    pass


class IngestionSchemaError(RuntimeError):
    pass


class IngestionStoreError(RuntimeError):
    pass


class DocumentIngestionStore(Protocol):
    def document_ids(
        self,
        *,
        owner_subject: str,
        source_key: str,
    ) -> set[str]: ...

    def write_chunk(
        self,
        *,
        vector: Sequence[float],
        owner_subject: str,
        source_key: str,
        chunk_index: int,
        text: str,
    ) -> str: ...

    def delete_ids(
        self,
        document_ids: Sequence[str],
    ) -> None: ...
