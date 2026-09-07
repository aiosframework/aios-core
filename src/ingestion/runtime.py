from src.core.rag_runtime import rag_document_store
from src.core.settings import settings
from src.embeddings.runtime import embedding_provider
from src.ingestion.authorized_service import AuthorizedDocumentIngestionService
from src.ingestion.haystack_store import HaystackIngestionStore
from src.ingestion.service import DocumentIngestionService

ingestion_store = HaystackIngestionStore(
    document_store=rag_document_store,
    dimensions=settings.EMBEDDING_DIMENSIONS,
    max_chunk_chars=settings.RAG_MAX_CHUNK_CHARS,
    max_source_key_chars=settings.RAG_MAX_SOURCE_KEY_CHARS,
)

document_ingestion_service = DocumentIngestionService(
    embedding_provider=embedding_provider,
    store=ingestion_store,
    chunk_size=settings.RAG_CHUNK_SIZE_CHARS,
    chunk_overlap=settings.RAG_CHUNK_OVERLAP_CHARS,
    max_document_chars=settings.RAG_MAX_DOCUMENT_CHARS,
)

authorized_document_ingestion_service = AuthorizedDocumentIngestionService(
    service=document_ingestion_service,
)
