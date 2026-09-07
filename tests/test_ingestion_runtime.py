from src.core.settings import settings
from src.ingestion.runtime import ingestion_store


def test_ingestion_runtime_uses_server_collection_contract():
    assert ingestion_store.collection_name == settings.RAG_COLLECTION_NAME
    assert ingestion_store.dimensions == settings.EMBEDDING_DIMENSIONS == 1536


def test_ingestion_runtime_uses_server_input_limits():
    assert ingestion_store.max_chunk_chars == settings.RAG_MAX_CHUNK_CHARS
    assert ingestion_store.max_source_key_chars == settings.RAG_MAX_SOURCE_KEY_CHARS


def test_document_ingestion_service_uses_shared_runtime_dependencies():
    from src.embeddings.runtime import embedding_provider
    from src.ingestion.runtime import document_ingestion_service

    assert document_ingestion_service._embedding_provider is embedding_provider
    assert document_ingestion_service._store is ingestion_store
    assert document_ingestion_service._chunk_size == settings.RAG_CHUNK_SIZE_CHARS
    assert document_ingestion_service._chunk_overlap == settings.RAG_CHUNK_OVERLAP_CHARS
    assert document_ingestion_service._max_document_chars == settings.RAG_MAX_DOCUMENT_CHARS


def test_authorized_document_ingestion_runtime_wraps_service():
    from src.ingestion.runtime import (
        authorized_document_ingestion_service,
        document_ingestion_service,
    )

    assert authorized_document_ingestion_service._service is document_ingestion_service
