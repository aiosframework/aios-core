import math
from collections.abc import Mapping, Sequence

from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.retrieval.base import (
    RetrievalStoreError,
    RetrievalValidationError,
    RetrievedChunk,
)


class QdrantRetrievalStore:
    def __init__(
        self,
        *,
        client: QdrantClient,
        collection_name: str,
        max_results: int,
    ):
        normalized_collection = collection_name.strip() if isinstance(collection_name, str) else ""

        if not normalized_collection:
            raise RetrievalValidationError("Retrieval collection configuration is invalid.")

        if (
            isinstance(max_results, bool)
            or not isinstance(max_results, int)
            or max_results < 1
            or max_results > 100
        ):
            raise RetrievalValidationError("Retrieval limit configuration is invalid.")

        self._client = client
        self.collection_name = normalized_collection
        self.max_results = max_results

    @staticmethod
    def _vector(
        vector: Sequence[float],
    ) -> list[float]:
        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence) or not vector:
            raise RetrievalValidationError("Retrieval vector is invalid.")

        normalized = []

        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RetrievalValidationError("Retrieval vector is invalid.")

            number = float(value)

            if not math.isfinite(number):
                raise RetrievalValidationError("Retrieval vector is invalid.")

            normalized.append(number)

        return normalized

    @staticmethod
    def _owner_subject(
        owner_subject: str,
    ) -> str:
        if not isinstance(owner_subject, str):
            raise RetrievalValidationError("Retrieval owner is invalid.")

        normalized = owner_subject.strip()

        if not normalized:
            raise RetrievalValidationError("Retrieval owner is invalid.")

        return normalized

    def _limit(
        self,
        limit: int,
    ) -> int:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 1
            or limit > self.max_results
        ):
            raise RetrievalValidationError("Retrieval limit is invalid.")

        return limit

    def search(
        self,
        *,
        vector: Sequence[float],
        owner_subject: str,
        limit: int = 5,
    ) -> list[RetrievedChunk]:
        normalized_vector = self._vector(vector)
        normalized_owner = self._owner_subject(owner_subject)
        normalized_limit = self._limit(limit)

        try:
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=normalized_vector,
                query_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="owner_subject",
                            match=models.MatchValue(value=normalized_owner),
                        )
                    ]
                ),
                limit=normalized_limit,
                with_payload=["text"],
                with_vectors=False,
            )
        except Exception as exc:
            raise RetrievalStoreError("Vector retrieval failed.") from exc

        points = getattr(
            response,
            "points",
            None,
        )

        if not isinstance(points, list):
            raise RetrievalStoreError("Vector retrieval returned invalid data.")

        results = []

        for point in points:
            payload = getattr(
                point,
                "payload",
                None,
            )

            score = getattr(
                point,
                "score",
                None,
            )

            if not isinstance(payload, Mapping):
                raise RetrievalStoreError("Vector retrieval returned invalid data.")

            text = payload.get("text")

            if (
                not isinstance(text, str)
                or not text.strip()
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
            ):
                raise RetrievalStoreError("Vector retrieval returned invalid data.")

            results.append(
                RetrievedChunk(
                    text=text.strip(),
                    score=float(score),
                )
            )

        return results
