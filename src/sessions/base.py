from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True)
class SessionMetadata:
    session_id: str
    profile: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class SessionRepository(Protocol):
    def record_turn(
        self,
        session_id: str,
        profile: str,
        message_increment: int = 2,
    ) -> SessionMetadata: ...

    def get(
        self,
        session_id: str,
    ) -> SessionMetadata | None: ...

    def delete(
        self,
        session_id: str,
    ) -> bool: ...


class SessionRepositoryError(RuntimeError):
    pass
