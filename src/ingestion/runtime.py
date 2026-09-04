from qdrant_client import QdrantClient

from src.core.settings import settings
from src.ingestion.qdrant_store import QdrantIngestionStore

ingestion_store = QdrantIngestionStore(
    client=QdrantClient(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
        timeout=2,
    ),
    collection_name=settings.RAG_COLLECTION_NAME,
    dimensions=settings.EMBEDDING_DIMENSIONS,
    max_chunk_chars=settings.RAG_MAX_CHUNK_CHARS,
    max_source_key_chars=settings.RAG_MAX_SOURCE_KEY_CHARS,
)
