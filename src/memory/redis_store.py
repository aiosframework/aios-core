import json

import redis

from src.memory.base import MemoryMessage


class RedisMemoryStore:
    def __init__(
        self,
        client: redis.Redis,
        ttl_seconds: int = 3600,
        namespace: str = "aios:memory",
    ):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than zero.")

        self.client = client
        self.ttl_seconds = ttl_seconds
        self.namespace = namespace

    def _key(self, session_id: str) -> str:
        normalized_session_id = session_id.strip()

        if not normalized_session_id:
            raise ValueError("session_id must not be empty.")

        return f"{self.namespace}:{normalized_session_id}"

    def append_message(
        self,
        session_id: str,
        message: MemoryMessage,
    ) -> None:
        key = self._key(session_id)

        payload = json.dumps(
            {
                "role": message.role,
                "content": message.content,
            }
        )

        self.client.rpush(key, payload)
        self.client.expire(key, self.ttl_seconds)

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
    ) -> list[MemoryMessage]:
        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        key = self._key(session_id)

        raw_messages = self.client.lrange(
            key,
            -limit,
            -1,
        )

        return [
            MemoryMessage(**json.loads(raw_message))
            for raw_message in raw_messages
        ]

    def clear(self, session_id: str) -> None:
        self.client.delete(self._key(session_id))
