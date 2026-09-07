from src.embeddings.base import EmbeddingProvider
from src.ingestion.base import (
    DocumentIngestionStore,
    IngestionStoreError,
)
from src.ingestion.chunking import chunk_document


class DocumentIngestionService:
    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider,
        store: DocumentIngestionStore,
        chunk_size: int,
        chunk_overlap: int,
        max_document_chars: int,
    ):
        self._embedding_provider = embedding_provider
        self._store = store
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._max_document_chars = max_document_chars

    def _rollback_new_ids(
        self,
        document_ids: set[str],
    ) -> None:
        if not document_ids:
            return

        try:
            self._store.delete_ids(sorted(document_ids))
        except Exception as exc:
            raise IngestionStoreError("Ingestion document rollback failed.") from exc

    def ingest_document(
        self,
        *,
        owner_subject: str,
        source_key: str,
        text: str,
    ) -> tuple[str, ...]:
        chunks = chunk_document(
            text,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            max_document_chars=(self._max_document_chars),
        )

        old_ids = self._store.document_ids(
            owner_subject=owner_subject,
            source_key=source_key,
        )

        embeddings = tuple(self._embedding_provider.embed(text=chunk.text) for chunk in chunks)

        written_ids = []

        try:
            for chunk, vector in zip(
                chunks,
                embeddings,
                strict=True,
            ):
                document_id = self._store.write_chunk(
                    vector=vector,
                    owner_subject=owner_subject,
                    source_key=source_key,
                    chunk_index=chunk.index,
                    text=chunk.text,
                )

                written_ids.append(document_id)

        except Exception:
            self._rollback_new_ids(set(written_ids) - old_ids)
            raise

        new_ids = set(written_ids)
        stale_ids = old_ids - new_ids

        if stale_ids:
            try:
                self._store.delete_ids(sorted(stale_ids))
            except Exception as exc:
                self._rollback_new_ids(new_ids - old_ids)
                raise IngestionStoreError("Ingestion document replacement failed.") from exc

        return tuple(written_ids)
