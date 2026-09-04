from collections.abc import Sequence

from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.ingestion.base import (
    IngestionSchemaError,
    IngestionStoreError,
    IngestionValidationError,
)
from src.ingestion.validation import (
    deterministic_point_id,
    normalize_bounded_text,
    normalize_owner,
    normalize_vector,
)


class QdrantIngestionStore:
    def __init__(
        self,
        *,
        client: QdrantClient,
        collection_name: str,
        dimensions: int,
        max_chunk_chars: int,
        max_source_key_chars: int,
    ):
        normalized_collection = collection_name.strip() if isinstance(collection_name, str) else ""

        if not normalized_collection:
            raise IngestionValidationError("Ingestion collection configuration is invalid.")

        if (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or dimensions < 1
            or dimensions > 65_536
        ):
            raise IngestionValidationError("Ingestion dimension configuration is invalid.")

        if (
            isinstance(max_chunk_chars, bool)
            or not isinstance(max_chunk_chars, int)
            or max_chunk_chars < 1
            or max_chunk_chars > 100_000
        ):
            raise IngestionValidationError("Ingestion chunk limit configuration is invalid.")

        if (
            isinstance(max_source_key_chars, bool)
            or not isinstance(max_source_key_chars, int)
            or max_source_key_chars < 1
            or max_source_key_chars > 10_000
        ):
            raise IngestionValidationError("Ingestion source limit configuration is invalid.")

        self._client = client
        self.collection_name = normalized_collection
        self.dimensions = dimensions
        self.max_chunk_chars = max_chunk_chars
        self.max_source_key_chars = max_source_key_chars

    def _get_collection(self):
        try:
            return self._client.get_collection(self.collection_name)
        except Exception as exc:
            raise IngestionStoreError("Ingestion collection operation failed.") from exc

    def _validate_schema(
        self,
        info,
    ) -> bool:
        try:
            vectors = info.config.params.vectors
        except AttributeError as exc:
            raise IngestionSchemaError("Ingestion collection schema is invalid.") from exc

        if not isinstance(
            vectors,
            models.VectorParams,
        ):
            raise IngestionSchemaError("Ingestion collection schema is invalid.")

        distance = getattr(
            vectors.distance,
            "value",
            vectors.distance,
        )

        if vectors.size != self.dimensions or distance != models.Distance.COSINE.value:
            raise IngestionSchemaError("Ingestion collection schema is invalid.")

        payload_schema = getattr(
            info,
            "payload_schema",
            None,
        )

        if not isinstance(
            payload_schema,
            dict,
        ):
            raise IngestionSchemaError("Ingestion collection schema is invalid.")

        owner_index = payload_schema.get("owner_subject")

        if owner_index is None:
            return False

        data_type = getattr(
            owner_index,
            "data_type",
            None,
        )

        data_type = getattr(
            data_type,
            "value",
            data_type,
        )

        if data_type != models.PayloadSchemaType.KEYWORD.value:
            raise IngestionSchemaError("Ingestion collection schema is invalid.")

        return True

    def ensure_collection(self) -> None:
        try:
            exists = self._client.collection_exists(self.collection_name)
        except Exception as exc:
            raise IngestionStoreError("Ingestion collection operation failed.") from exc

        if not exists:
            try:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.dimensions,
                        distance=models.Distance.COSINE,
                    ),
                )
            except Exception as exc:
                raise IngestionStoreError("Ingestion collection operation failed.") from exc

        info = self._get_collection()

        if self._validate_schema(info):
            return

        try:
            self._client.create_payload_index(
                collection_name=self.collection_name,
                field_name="owner_subject",
                field_schema=(models.PayloadSchemaType.KEYWORD),
                wait=True,
            )
        except Exception as exc:
            raise IngestionStoreError("Ingestion collection operation failed.") from exc

        info = self._get_collection()

        if not self._validate_schema(info):
            raise IngestionSchemaError("Ingestion collection schema is invalid.")

    def upsert_chunk(
        self,
        *,
        vector: Sequence[float],
        owner_subject: str,
        source_key: str,
        text: str,
    ) -> str:
        normalized_owner = normalize_owner(owner_subject)
        normalized_source = normalize_bounded_text(
            source_key,
            limit=self.max_source_key_chars,
            error_message="Ingestion source is invalid.",
        )
        normalized_text = normalize_bounded_text(
            text,
            limit=self.max_chunk_chars,
            error_message="Ingestion text is invalid.",
        )
        normalized_vector = normalize_vector(
            vector,
            dimensions=self.dimensions,
        )

        point_id = deterministic_point_id(
            owner_subject=normalized_owner,
            source_key=normalized_source,
            text=normalized_text,
        )

        self.ensure_collection()

        point = models.PointStruct(
            id=point_id,
            vector=normalized_vector,
            payload={
                "owner_subject": normalized_owner,
                "source_key": normalized_source,
                "text": normalized_text,
            },
        )

        try:
            self._client.upsert(
                collection_name=self.collection_name,
                points=[point],
                wait=True,
            )
        except Exception as exc:
            raise IngestionStoreError("Ingestion upsert failed.") from exc

        return point_id
