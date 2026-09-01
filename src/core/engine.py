import httpx
import psycopg
import redis
from qdrant_client import QdrantClient

from src.core.settings import settings


class AIEngineError(RuntimeError):
    pass


class AIEngine:

    def _litellm_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {settings.LITELLM_MASTER_KEY}",
        }

    def _postgres_ready(self) -> bool:
        try:
            with psycopg.connect(
                host=settings.POSTGRES_HOST,
                port=settings.POSTGRES_PORT,
                dbname=settings.POSTGRES_DB,
                user=settings.POSTGRES_USER,
                password=settings.POSTGRES_PASSWORD,
                connect_timeout=2,
            ) as connection, connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                return cursor.fetchone() == (1,)
        except Exception:  # noqa: BLE001
            # Health probes must report unavailable instead of propagating dependency errors.
            return False

    def _redis_ready(self) -> bool:
        try:
            client = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                socket_connect_timeout=2,
            )
            return bool(client.ping())
        except Exception:  # noqa: BLE001
            # Health probes must report unavailable instead of propagating dependency errors.
            return False

    def _qdrant_ready(self) -> bool:
        try:
            client = QdrantClient(
                host=settings.QDRANT_HOST,
                port=settings.QDRANT_PORT,
                timeout=2,
            )
            client.get_collections()
            return True
        except Exception:  # noqa: BLE001
            # Health probes must report unavailable instead of propagating dependency errors.
            return False

    def _litellm_ready(self) -> bool:
        try:
            response = httpx.get(
                f"{settings.LITELLM_URL.rstrip('/')}/v1/models",
                headers=self._litellm_headers(),
                timeout=2,
            )
            return response.status_code == 200
        except Exception:  # noqa: BLE001
            # Health probes must report unavailable instead of propagating dependency errors.
            return False

    def health(self):
        memory_ready = all([
            self._postgres_ready(),
            self._redis_ready(),
            self._qdrant_ready(),
        ])

        return {
            "engine": "online",
            "agents": 0,
            "memory": "ready" if memory_ready else "unavailable",
            "llm": "gateway_ready" if self._litellm_ready() else "unavailable",
        }

    def chat(self, message: str) -> dict[str, str]:
        model = settings.LITELLM_MODEL

        try:
            response = httpx.post(
                f"{settings.LITELLM_URL.rstrip('/')}/v1/chat/completions",
                headers={
                    **self._litellm_headers(),
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": message,
                        }
                    ],
                    "max_tokens": 300,
                },
                timeout=60,
            )
        except httpx.RequestError as exc:
            raise AIEngineError("LiteLLM gateway is unreachable.") from exc

        if response.status_code != 200:
            try:
                payload = response.json()
                detail = payload.get("error", {}).get(
                    "message",
                    "Upstream model request failed.",
                )
            except ValueError:
                detail = "Upstream model request failed."

            raise AIEngineError(
                f"LiteLLM returned HTTP {response.status_code}: {detail}"
            )

        try:
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise AIEngineError(
                "LiteLLM returned an unexpected response."
            ) from exc

        if not isinstance(content, str):
            raise AIEngineError(
                "LiteLLM returned an empty response."
            )

        return {
            "model": model,
            "response": content,
        }


engine = AIEngine()
