import json

import redis

from src.memory.base import MemoryMessage
from src.memory.redis_store import RedisMemoryStore


class FakeRedis:
    def __init__(self):
        self.data: dict[str, list[str]] = {}
        self.expirations: dict[str, int] = {}

    def rpush(self, key: str, value: str):
        self.data.setdefault(key, []).append(value)

    def expire(self, key: str, ttl: int):
        self.expirations[key] = ttl

    def lrange(
        self,
        key: str,
        start: int,
        end: int,
    ):
        values = self.data.get(key, [])

        if start < 0:
            start = max(len(values) + start, 0)

        if end == -1:
            return values[start:]

        return values[start : end + 1]

    def delete(self, key: str):
        self.data.pop(key, None)
        self.expirations.pop(key, None)


def build_store():
    return RedisMemoryStore(
        client=FakeRedis(),
        ttl_seconds=1800,
    )


def test_append_and_get_messages():
    store = build_store()

    store.append_message(
        "session-1",
        MemoryMessage(
            role="user",
            content="Hello",
        ),
    )

    store.append_message(
        "session-1",
        MemoryMessage(
            role="assistant",
            content="Hi",
        ),
    )

    assert store.get_messages("session-1") == [
        MemoryMessage(
            role="user",
            content="Hello",
        ),
        MemoryMessage(
            role="assistant",
            content="Hi",
        ),
    ]


def test_message_ttl_is_applied():
    client = FakeRedis()

    store = RedisMemoryStore(
        client=client,
        ttl_seconds=1800,
    )

    store.append_message(
        "session-1",
        MemoryMessage(
            role="user",
            content="Hello",
        ),
    )

    assert client.expirations["aios:memory:session-1"] == 1800


def test_get_messages_respects_limit():
    store = build_store()

    for index in range(5):
        store.append_message(
            "session-1",
            MemoryMessage(
                role="user",
                content=f"message-{index}",
            ),
        )

    messages = store.get_messages(
        "session-1",
        limit=2,
    )

    assert [message.content for message in messages] == [
        "message-3",
        "message-4",
    ]


def test_clear_session_memory():
    store = build_store()

    store.append_message(
        "session-1",
        MemoryMessage(
            role="user",
            content="Hello",
        ),
    )

    store.clear("session-1")

    assert store.get_messages("session-1") == []


def test_rejects_empty_session_id():
    store = build_store()

    try:
        store.get_messages("   ")
    except ValueError as exc:
        assert str(exc) == "session_id must not be empty."
    else:
        raise AssertionError("Expected ValueError")


def test_rejects_invalid_limit():
    store = build_store()

    try:
        store.get_messages(
            "session-1",
            limit=0,
        )
    except ValueError as exc:
        assert str(exc) == "limit must be greater than zero."
    else:
        raise AssertionError("Expected ValueError")


class FailingRedis(FakeRedis):
    def rpush(self, key: str, value: str):
        raise redis.ConnectionError("redis unavailable")

    def lrange(self, key: str, start: int, end: int):
        raise redis.ConnectionError("redis unavailable")

    def delete(self, key: str):
        raise redis.ConnectionError("redis unavailable")


def test_redis_failure_is_wrapped():
    from src.memory.base import MemoryStoreError

    store = RedisMemoryStore(
        client=FailingRedis(),
        ttl_seconds=1800,
    )

    try:
        store.get_messages("session-1")
    except MemoryStoreError as exc:
        assert str(exc) == "Redis memory store is unavailable."
    else:
        raise AssertionError("Expected MemoryStoreError")



class RecordingPipeline:
    def __init__(self, client):
        self.client = client

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        return False

    def delete(self, key):
        self.client.commands.append(
            ("delete", key)
        )
        return self

    def rpush(self, key, *values):
        self.client.commands.append(
            ("rpush", key, values)
        )
        return self

    def expire(self, key, ttl):
        self.client.commands.append(
            ("expire", key, ttl)
        )
        return self

    def execute(self):
        self.client.commands.append(
            ("execute",)
        )
        return []


class RecordingRedis:
    def __init__(self):
        self.commands = []

    def pipeline(self, transaction=True):
        assert transaction is True

        return RecordingPipeline(self)


def test_replace_messages_uses_atomic_pipeline():
    client = RecordingRedis()

    store = RedisMemoryStore(
        client=client,
        ttl_seconds=1800,
    )

    store.replace_messages(
        "session-1",
        [
            MemoryMessage(
                role="user",
                content="hello",
            ),
            MemoryMessage(
                role="assistant",
                content="hi",
            ),
        ],
    )

    assert client.commands[0] == (
        "delete",
        "aios:memory:session-1",
    )

    command, key, payloads = client.commands[1]

    assert command == "rpush"
    assert key == "aios:memory:session-1"

    assert [
        json.loads(payload)
        for payload in payloads
    ] == [
        {
            "role": "user",
            "content": "hello",
        },
        {
            "role": "assistant",
            "content": "hi",
        },
    ]

    assert client.commands[2] == (
        "expire",
        "aios:memory:session-1",
        1800,
    )

    assert client.commands[3] == (
        "execute",
    )
