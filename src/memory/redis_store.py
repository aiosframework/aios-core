import json

import redis

from src.memory.base import MemoryMessage, MemoryStoreError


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

        try:
            self.client.rpush(key, payload)
            self.client.expire(key, self.ttl_seconds)
        except redis.RedisError as exc:
            raise MemoryStoreError(
                "Redis memory store is unavailable."
            ) from exc

    def replace_messages(
        self,
        session_id: str,
        messages: list[MemoryMessage],
    ) -> None:
        key = self._key(session_id)

        payloads = [
            json.dumps(
                {
                    "role": message.role,
                    "content": message.content,
                }
            )
            for message in messages
        ]

        try:
            with self.client.pipeline(
                transaction=True
            ) as pipeline:
                pipeline.delete(key)

                if payloads:
                    pipeline.rpush(
                        key,
                        *payloads,
                    )
                    pipeline.expire(
                        key,
                        self.ttl_seconds,
                    )

                pipeline.execute()
        except redis.RedisError as exc:
            raise MemoryStoreError(
                "Redis memory store is unavailable."
            ) from exc

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
    ) -> list[MemoryMessage]:
        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        key = self._key(session_id)

        try:
            raw_messages = self.client.lrange(
                key,
                -limit,
                -1,
            )
        except redis.RedisError as exc:
            raise MemoryStoreError(
                "Redis memory store is unavailable."
            ) from exc

        try:
            return [
                MemoryMessage(**json.loads(raw_message))
                for raw_message in raw_messages
            ]
        except (json.JSONDecodeError, TypeError) as exc:
            raise MemoryStoreError(
                "Redis memory store contains invalid message data."
            ) from exc

    def clear(self, session_id: str) -> None:
        try:
            self.client.delete(self._key(session_id))
        except redis.RedisError as exc:
            raise MemoryStoreError(
                "Redis memory store is unavailable."
            ) from exc
