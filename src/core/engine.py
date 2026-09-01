import psycopg
import redis
from qdrant_client import QdrantClient

from src.core.settings import settings
from src.llm.gateway import LLMGatewayError, llm_gateway
from src.llm.router import ModelRoutingError, model_router


class AIEngineError(RuntimeError):
    pass


class AIEngineInputError(ValueError):
    pass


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
            ) as connection, connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                return cursor.fetchone() == (1,)
        except Exception:  # noqa: BLE001
            # Health probes report unavailable instead of propagating dependency errors.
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
            # Health probes report unavailable instead of propagating dependency errors.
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
            # Health probes report unavailable instead of propagating dependency errors.
            return False

    def health(self):
        memory_ready = all(
            [
                self._postgres_ready(),
                self._redis_ready(),
                self._qdrant_ready(),
            ]
        )

        return {
            "engine": "online",
            "agents": 0,
            "memory": "ready" if memory_ready else "unavailable",
            "llm": "gateway_ready" if llm_gateway.is_ready() else "unavailable",
        }

    def chat(
        self,
        message: str,
        profile: str = "free",
    ) -> dict[str, str]:
        try:
            model = model_router.select(profile)
        except ModelRoutingError as exc:
            raise AIEngineInputError(str(exc)) from exc

        try:
            return llm_gateway.chat(
                message,
                model=model,
            )
        except LLMGatewayError as exc:
            raise AIEngineError(str(exc)) from exc


engine = AIEngine()
