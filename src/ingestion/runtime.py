from src.core.rag_runtime import rag_document_store
from src.core.settings import settings
from src.ingestion.haystack_store import HaystackIngestionStore

ingestion_store = HaystackIngestionStore(
    document_store=rag_document_store,
    dimensions=settings.EMBEDDING_DIMENSIONS,
    max_chunk_chars=settings.RAG_MAX_CHUNK_CHARS,
    max_source_key_chars=settings.RAG_MAX_SOURCE_KEY_CHARS,
)
