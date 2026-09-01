from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class MemoryMessage:
    role: str
    content: str


class MemoryStore(Protocol):
    def append_message(
        self,
        session_id: str,
        message: MemoryMessage,
    ) -> None: ...

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
    ) -> list[MemoryMessage]: ...

    def replace_messages(
        self,
        session_id: str,
        messages: list[MemoryMessage],
    ) -> None: ...

    def clear(self, session_id: str) -> None: ...



class MemoryStoreError(RuntimeError):
    pass
