from qdrant_client import QdrantClient

from src.core.settings import settings
from src.retrieval.qdrant_store import QdrantRetrievalStore

retrieval_store = QdrantRetrievalStore(
    client=QdrantClient(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
        timeout=2,
    ),
    collection_name=settings.RAG_COLLECTION_NAME,
    max_results=settings.RAG_MAX_RESULTS,
)
