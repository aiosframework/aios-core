from src.core.settings import settings
from src.ingestion.runtime import ingestion_store


def test_ingestion_runtime_uses_server_collection_contract():
    assert ingestion_store.collection_name == settings.RAG_COLLECTION_NAME
    assert ingestion_store.dimensions == settings.EMBEDDING_DIMENSIONS == 1536


def test_ingestion_runtime_uses_server_input_limits():
    assert ingestion_store.max_chunk_chars == settings.RAG_MAX_CHUNK_CHARS
    assert ingestion_store.max_source_key_chars == settings.RAG_MAX_SOURCE_KEY_CHARS
