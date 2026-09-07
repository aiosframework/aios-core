from src.core.rag_runtime import rag_document_store
from src.core.settings import settings
from src.embeddings.runtime import embedding_provider
from src.retrieval.haystack_store import HaystackRetrievalStore

retrieval_store = HaystackRetrievalStore(
    document_store=rag_document_store,
    max_results=settings.RAG_MAX_RESULTS,
)

from src.retrieval.service import ChatRAGService

chat_rag_service = ChatRAGService(
    embedding_provider=embedding_provider,
    store=retrieval_store,
    max_results=settings.RAG_MAX_RESULTS,
    max_query_chars=settings.EMBEDDING_MAX_INPUT_CHARS,
    max_context_chars=settings.RAG_CONTEXT_MAX_CHARS,
)
