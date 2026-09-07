from collections.abc import Sequence

from haystack import Document
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from src.ingestion.base import (
    IngestionStoreError,
)
from src.ingestion.validation import (
    deterministic_point_id,
    normalize_bounded_text,
    normalize_chunk_index,
    normalize_owner,
    normalize_vector,
)


class HaystackIngestionStore:
    def __init__(
        self,
        *,
        document_store: QdrantDocumentStore,
        dimensions: int,
        max_chunk_chars: int,
        max_source_key_chars: int,
    ):
        self._document_store = document_store
        self.collection_name = str(getattr(document_store, "index", "")).strip()
        self.dimensions = dimensions
        self.max_chunk_chars = max_chunk_chars
        self.max_source_key_chars = max_source_key_chars

    def _document_filter(
        self,
        *,
        owner_subject: str,
        source_key: str,
    ) -> dict:
        return {
            "operator": "AND",
            "conditions": [
                {
                    "field": "meta.owner_subject",
                    "operator": "==",
                    "value": owner_subject,
                },
                {
                    "field": "meta.source_key",
                    "operator": "==",
                    "value": source_key,
                },
            ],
        }

    def document_ids(
        self,
        *,
        owner_subject: str,
        source_key: str,
    ) -> set[str]:
        owner = normalize_owner(owner_subject)
        source = normalize_bounded_text(
            source_key,
            limit=self.max_source_key_chars,
            error_message="Ingestion source is invalid.",
        )

        try:
            documents = self._document_store.filter_documents(
                self._document_filter(
                    owner_subject=owner,
                    source_key=source,
                )
            )
        except Exception as exc:
            raise IngestionStoreError("Ingestion document inventory failed.") from exc

        return {str(document.id) for document in documents}

    def write_chunk(
        self,
        *,
        vector: Sequence[float],
        owner_subject: str,
        source_key: str,
        chunk_index: int,
        text: str,
    ) -> str:
        owner = normalize_owner(owner_subject)
        source = normalize_bounded_text(
            source_key,
            limit=self.max_source_key_chars,
            error_message="Ingestion source is invalid.",
        )
        index = normalize_chunk_index(chunk_index)
        content = normalize_bounded_text(
            text,
            limit=self.max_chunk_chars,
            error_message="Ingestion text is invalid.",
        )
        embedding = normalize_vector(
            vector,
            dimensions=self.dimensions,
        )

        document_id = deterministic_point_id(
            owner_subject=owner,
            source_key=source,
            chunk_index=index,
            text=content,
        )

        document = Document(
            id=document_id,
            content=content,
            meta={
                "owner_subject": owner,
                "source_key": source,
                "chunk_index": index,
            },
            embedding=embedding,
        )

        try:
            self._document_store.write_documents(
                [document],
                policy=DuplicatePolicy.OVERWRITE,
            )
        except Exception as exc:
            raise IngestionStoreError("Ingestion document write failed.") from exc

        return document_id

    def delete_ids(
        self,
        document_ids: Sequence[str],
    ) -> None:
        ids = [str(document_id) for document_id in document_ids]

        if not ids:
            return

        try:
            self._document_store.delete_documents(ids)
        except Exception as exc:
            raise IngestionStoreError("Ingestion document cleanup failed.") from exc
