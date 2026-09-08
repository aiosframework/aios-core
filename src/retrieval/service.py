from dataclasses import dataclass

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


@dataclass(frozen=True)
class ChatRAGSource:
    label: str
    source_key: str


@dataclass(frozen=True)
class ChatRAGResult:
    context: str
    sources: tuple[ChatRAGSource, ...]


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
    ) -> ChatRAGResult | None:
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

        source_labels: dict[str, str] = {}
        sources: list[ChatRAGSource] = []
        context_parts: list[str] = []
        used_chars = 0

        for chunk in chunks:
            if not isinstance(chunk.source_key, str) or not chunk.source_key.strip():
                raise ChatRAGError("Chat retrieval failed.")

            source_key = chunk.source_key.strip()
            label = source_labels.get(source_key)
            is_new_source = label is None

            if label is None:
                label = f"Source {len(sources) + 1}"

            separator = "\n\n" if context_parts else ""
            header = f"[{label}]\n"
            available = self.max_context_chars - used_chars - len(separator) - len(header)

            if available < 1:
                break

            chunk_text = chunk.text.strip()
            projected_text = chunk_text[:available].rstrip()

            if not projected_text:
                break

            if is_new_source:
                source_labels[source_key] = label
                sources.append(
                    ChatRAGSource(
                        label=label,
                        source_key=source_key,
                    )
                )

            part = separator + header + projected_text
            context_parts.append(part)
            used_chars += len(part)

            if len(projected_text) < len(chunk_text):
                break

        context = "".join(context_parts)

        if not context:
            return None

        return ChatRAGResult(
            context=context,
            sources=tuple(sources),
        )
