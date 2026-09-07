from src.embeddings.base import (
    EmbeddingProvider,
    EmbeddingProviderError,
    EmbeddingValidationError,
)
from src.retrieval.base import (
    RetrievalStore,
    RetrievalStoreError,
    RetrievalValidationError,
)


class ChatRAGError(RuntimeError):
    pass


class ChatRAGService:
    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider,
        store: RetrievalStore,
        max_results: int,
        max_query_chars: int,
        max_context_chars: int,
    ):
        for value in (
            max_results,
            max_query_chars,
            max_context_chars,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Chat retrieval configuration is invalid.")

        if max_results > 100:
            raise ValueError("Chat retrieval configuration is invalid.")

        self._embedding_provider = embedding_provider
        self._store = store
        self.max_results = max_results
        self.max_query_chars = max_query_chars
        self.max_context_chars = max_context_chars

    def build_context(
        self,
        *,
        message: str,
        owner_subject: str,
    ) -> str | None:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Chat retrieval query is invalid.")

        query = message.strip()[: self.max_query_chars]

        try:
            vector = self._embedding_provider.embed(
                text=query,
            )
            chunks = self._store.search(
                vector=vector,
                owner_subject=owner_subject,
                limit=self.max_results,
            )
        except (
            EmbeddingValidationError,
            EmbeddingProviderError,
            RetrievalValidationError,
            RetrievalStoreError,
        ) as exc:
            raise ChatRAGError("Chat retrieval failed.") from exc

        if not chunks:
            return None

        context = "\n\n".join(
            f"[Chunk {index}]\n{chunk.text}"
            for index, chunk in enumerate(
                chunks,
                start=1,
            )
        )

        normalized = context[: self.max_context_chars].rstrip()

        return normalized or None
