from haystack_integrations.document_stores.qdrant import (
    QdrantDocumentStore,
)
from qdrant_client.http import models

from src.core.settings import settings

rag_document_store = QdrantDocumentStore(
    host=settings.QDRANT_HOST,
    port=settings.QDRANT_PORT,
    timeout=2,
    index=settings.RAG_COLLECTION_NAME,
    embedding_dim=settings.EMBEDDING_DIMENSIONS,
    similarity="cosine",
    recreate_index=False,
    progress_bar=False,
    return_embedding=False,
    wait_result_from_api=True,
    payload_fields_to_index=[
        {
            "field_name": "meta.owner_subject",
            "field_schema": models.PayloadSchemaType.KEYWORD,
        },
        {
            "field_name": "meta.source_key",
            "field_schema": models.PayloadSchemaType.KEYWORD,
        },
    ],
)
