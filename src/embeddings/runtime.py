from src.core.settings import settings
from src.embeddings.litellm_provider import (
    LiteLLMEmbeddingProvider,
)

embedding_provider = LiteLLMEmbeddingProvider(
    base_url=settings.LITELLM_URL,
    api_key=settings.LITELLM_MASTER_KEY,
    model=settings.LITELLM_EMBEDDING_MODEL,
    max_input_chars=settings.EMBEDDING_MAX_INPUT_CHARS,
    dimensions=settings.EMBEDDING_DIMENSIONS,
    max_dimensions=settings.EMBEDDING_MAX_DIMENSIONS,
)
