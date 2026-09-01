import httpx
import psycopg
import redis
from qdrant_client import QdrantClient

from src.core.settings import settings


class AIEngine:

    def _postgres_ready(self) -> bool:
        try:
            with psycopg.connect(
                host=settings.POSTGRES_HOST,
                port=settings.POSTGRES_PORT,
                dbname=settings.POSTGRES_DB,
                user=settings.POSTGRES_USER,
                password=settings.POSTGRES_PASSWORD,
                connect_timeout=2,
            ) as connection:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT 1")
                    return cursor.fetchone() == (1,)
        except Exception:
            return False

    def _redis_ready(self) -> bool:
        try:
            client = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                socket_connect_timeout=2,
            )
            return bool(client.ping())
        except Exception:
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
        except Exception:
            return False

    def _litellm_reachable(self) -> bool:
        try:
            response = httpx.get(
                settings.LITELLM_URL,
                timeout=2,
            )
            return response.status_code == 200
        except Exception:
            return False

    def health(self):
        memory_ready = all([
            self._postgres_ready(),
            self._redis_ready(),
            self._qdrant_ready(),
        ])

        litellm_reachable = self._litellm_reachable()

        return {
            "engine": "online",
            "agents": 0,
            "memory": "ready" if memory_ready else "unavailable",
            "llm": "gateway_reachable" if litellm_reachable else "unavailable",
        }


engine = AIEngine()
