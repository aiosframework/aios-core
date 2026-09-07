from src.api import main as api_main
from src.core.rag_runtime import rag_document_store
from src.core.settings import settings
from src.ingestion.runtime import ingestion_store
from src.retrieval.runtime import retrieval_store


def test_runtime_uses_server_controlled_settings():
    assert rag_document_store.index == settings.RAG_COLLECTION_NAME

    assert ingestion_store.collection_name == settings.RAG_COLLECTION_NAME
    assert ingestion_store.dimensions == settings.EMBEDDING_DIMENSIONS

    assert retrieval_store.collection_name == settings.RAG_COLLECTION_NAME
    assert retrieval_store.max_results == settings.RAG_MAX_RESULTS

    assert ingestion_store._document_store is rag_document_store
    assert retrieval_store._retriever._document_store is rag_document_store


def test_no_public_vector_retrieval_route_exists():
    paths = {getattr(route, "path", "") for route in api_main.app.routes}

    assert "/retrieval" not in paths
    assert "/vectors" not in paths
    assert "/rag/search" not in paths
