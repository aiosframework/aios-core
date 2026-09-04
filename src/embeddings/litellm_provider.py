import math

import httpx

from src.embeddings.base import (
    EmbeddingProviderError,
    EmbeddingValidationError,
)


class LiteLLMEmbeddingProvider:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        max_input_chars: int,
        dimensions: int,
        max_dimensions: int,
    ):
        normalized_url = base_url.strip().rstrip("/") if isinstance(base_url, str) else ""
        normalized_model = model.strip() if isinstance(model, str) else ""

        if not normalized_url:
            raise EmbeddingValidationError("Embedding endpoint configuration is invalid.")

        if not isinstance(api_key, str) or not api_key.strip():
            raise EmbeddingValidationError("Embedding authentication configuration is invalid.")

        if not normalized_model:
            raise EmbeddingValidationError("Embedding model configuration is invalid.")

        if (
            isinstance(max_input_chars, bool)
            or not isinstance(max_input_chars, int)
            or max_input_chars < 1
            or max_input_chars > 100_000
        ):
            raise EmbeddingValidationError("Embedding input limit configuration is invalid.")

        if (
            isinstance(max_dimensions, bool)
            or not isinstance(max_dimensions, int)
            or max_dimensions < 1
            or max_dimensions > 65_536
        ):
            raise EmbeddingValidationError("Embedding dimension limit configuration is invalid.")

        if (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or dimensions < 1
            or dimensions > max_dimensions
        ):
            raise EmbeddingValidationError("Embedding dimension configuration is invalid.")

        self._base_url = normalized_url
        self._api_key = api_key.strip()
        self.model = normalized_model
        self.max_input_chars = max_input_chars
        self.dimensions = dimensions
        self.max_dimensions = max_dimensions

    def _normalize_text(
        self,
        text: str,
    ) -> str:
        if not isinstance(text, str):
            raise EmbeddingValidationError("Embedding input is invalid.")

        normalized = text.strip()

        if not normalized:
            raise EmbeddingValidationError("Embedding input is invalid.")

        if len(normalized) > self.max_input_chars:
            raise EmbeddingValidationError("Embedding input exceeds the configured limit.")

        return normalized

    def embed(
        self,
        *,
        text: str,
    ) -> list[float]:
        normalized_text = self._normalize_text(text)

        try:
            response = httpx.post(
                f"{self._base_url}/v1/embeddings",
                headers={"Authorization": (f"Bearer {self._api_key}")},
                json={
                    "model": self.model,
                    "input": normalized_text,
                    "dimensions": self.dimensions,
                },
                timeout=10,
            )
        except httpx.HTTPError as exc:
            raise EmbeddingProviderError("Embedding request failed.") from exc

        if response.status_code != 200:
            raise EmbeddingProviderError("Embedding request failed.")

        try:
            payload = response.json()
        except ValueError as exc:
            raise EmbeddingProviderError("Embedding response is invalid.") from exc

        if not isinstance(payload, dict):
            raise EmbeddingProviderError("Embedding response is invalid.")

        data = payload.get("data")

        if not isinstance(data, list) or len(data) != 1:
            raise EmbeddingProviderError("Embedding response is invalid.")

        item = data[0]

        if not isinstance(item, dict):
            raise EmbeddingProviderError("Embedding response is invalid.")

        embedding = item.get("embedding")

        if not isinstance(embedding, list) or len(embedding) != self.dimensions:
            raise EmbeddingProviderError("Embedding response is invalid.")

        if not isinstance(embedding, list) or not embedding or len(embedding) > self.max_dimensions:
            raise EmbeddingProviderError("Embedding response is invalid.")

        normalized_vector = []

        for value in embedding:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingProviderError("Embedding response is invalid.")

            number = float(value)

            if not math.isfinite(number):
                raise EmbeddingProviderError("Embedding response is invalid.")

            normalized_vector.append(number)

        return normalized_vector
