from dataclasses import dataclass

from src.ingestion.base import IngestionValidationError


@dataclass(frozen=True)
class DocumentChunk:
    index: int
    text: str


def chunk_document(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    max_document_chars: int,
) -> tuple[DocumentChunk, ...]:
    if not isinstance(text, str):
        raise IngestionValidationError("Ingestion document is invalid.")

    normalized = text.strip()

    if not normalized:
        raise IngestionValidationError("Ingestion document is invalid.")

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise IngestionValidationError("Ingestion chunk configuration is invalid.")

    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise IngestionValidationError("Ingestion chunk configuration is invalid.")

    if (
        isinstance(max_document_chars, bool)
        or not isinstance(max_document_chars, int)
        or max_document_chars < 1
    ):
        raise IngestionValidationError("Ingestion document limit is invalid.")

    if len(normalized) > max_document_chars:
        raise IngestionValidationError("Ingestion document is too large.")

    step = chunk_size - chunk_overlap
    chunks = []

    start = 0
    index = 0

    while start < len(normalized):
        chunk_text = normalized[start : start + chunk_size]

        chunks.append(
            DocumentChunk(
                index=index,
                text=chunk_text,
            )
        )

        if start + chunk_size >= len(normalized):
            break

        start += step
        index += 1

    return tuple(chunks)
