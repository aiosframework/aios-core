import hashlib
import math
import uuid
from collections.abc import Sequence

from src.ingestion.base import IngestionValidationError


def normalize_owner(owner_subject: str) -> str:
    if not isinstance(owner_subject, str):
        raise IngestionValidationError("Ingestion owner is invalid.")

    normalized = owner_subject.strip()

    if not normalized:
        raise IngestionValidationError("Ingestion owner is invalid.")

    return normalized


def normalize_bounded_text(
    value: str,
    *,
    limit: int,
    error_message: str,
) -> str:
    if not isinstance(value, str):
        raise IngestionValidationError(error_message)

    normalized = value.strip()

    if not normalized or len(normalized) > limit:
        raise IngestionValidationError(error_message)

    return normalized


def normalize_vector(
    vector: Sequence[float],
    *,
    dimensions: int,
) -> list[float]:
    if (
        isinstance(vector, (str, bytes))
        or not isinstance(vector, Sequence)
        or len(vector) != dimensions
    ):
        raise IngestionValidationError("Ingestion vector is invalid.")

    normalized = []

    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise IngestionValidationError("Ingestion vector is invalid.")

        number = float(value)

        if not math.isfinite(number):
            raise IngestionValidationError("Ingestion vector is invalid.")

        normalized.append(number)

    return normalized


def normalize_chunk_index(
    chunk_index: int,
) -> int:
    if (
        isinstance(chunk_index, bool)
        or not isinstance(chunk_index, int)
        or chunk_index < 0
        or chunk_index > 1_000_000
    ):
        raise IngestionValidationError("Ingestion chunk index is invalid.")

    return chunk_index


def deterministic_point_id(
    owner_subject: str,
    source_key: str,
    chunk_index: int,
    text: str,
) -> str:
    content_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            (f"aios-rag:{owner_subject}:{source_key}:{chunk_index}:{content_digest}"),
        )
    )
