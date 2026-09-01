import redis

from src.core.settings import settings
from src.memory.redis_store import RedisMemoryStore

redis_client = redis.Redis(
    host=settings.REDIS_HOST,
    port=settings.REDIS_PORT,
    decode_responses=True,
)

memory_store = RedisMemoryStore(
    client=redis_client,
    ttl_seconds=settings.MEMORY_TTL_SECONDS,
)
