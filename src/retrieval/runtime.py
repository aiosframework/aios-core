from src.core.rag_runtime import rag_document_store
from src.core.settings import settings
from src.retrieval.haystack_store import HaystackRetrievalStore

retrieval_store = HaystackRetrievalStore(
    document_store=rag_document_store,
    max_results=settings.RAG_MAX_RESULTS,
)
