import math
from collections.abc import Mapping, Sequence

from haystack_integrations.components.retrievers.qdrant import (
    QdrantEmbeddingRetriever,
)
from haystack_integrations.document_stores.qdrant import (
    QdrantDocumentStore,
)

from src.retrieval.base import (
    RetrievalStoreError,
    RetrievalValidationError,
    RetrievedChunk,
)


class HaystackRetrievalStore:
    def __init__(
        self,
        *,
        document_store: QdrantDocumentStore,
        max_results: int,
    ):
        if (
            isinstance(max_results, bool)
            or not isinstance(max_results, int)
            or max_results < 1
            or max_results > 100
        ):
            raise RetrievalValidationError("Retrieval limit configuration is invalid.")

        self.max_results = max_results
        self.collection_name = str(getattr(document_store, "index", "")).strip()
        self._retriever = QdrantEmbeddingRetriever(
            document_store=document_store,
            top_k=max_results,
            return_embedding=False,
            filter_policy="replace",
        )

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

    @staticmethod
    def _owner_filter(
        owner_subject: str,
    ) -> dict:
        return {
            "field": "meta.owner_subject",
            "operator": "==",
            "value": owner_subject,
        }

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
            response = self._retriever.run(
                query_embedding=normalized_vector,
                filters=self._owner_filter(normalized_owner),
                top_k=normalized_limit,
                return_embedding=False,
            )
        except Exception as exc:
            raise RetrievalStoreError("Vector retrieval failed.") from exc

        if not isinstance(response, dict):
            raise RetrievalStoreError("Vector retrieval returned invalid data.")

        documents = response.get("documents")

        if not isinstance(documents, list):
            raise RetrievalStoreError("Vector retrieval returned invalid data.")

        results = []

        for document in documents:
            text = getattr(
                document,
                "content",
                None,
            )
            score = getattr(
                document,
                "score",
                None,
            )
            meta = getattr(
                document,
                "meta",
                None,
            )

            if not isinstance(meta, Mapping):
                raise RetrievalStoreError("Vector retrieval returned invalid data.")

            document_owner = meta.get("owner_subject")
            source_key = meta.get("source_key")

            if (
                not isinstance(text, str)
                or not text.strip()
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or document_owner != normalized_owner
                or not isinstance(source_key, str)
                or not source_key.strip()
            ):
                raise RetrievalStoreError("Vector retrieval returned invalid data.")

            results.append(
                RetrievedChunk(
                    text=text.strip(),
                    score=float(score),
                    source_key=source_key.strip(),
                )
            )

        return results
