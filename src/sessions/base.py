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
    owner_subject: str | None = None


class SessionRepository(Protocol):
    def record_turn(
        self,
        session_id: str,
        profile: str,
        message_increment: int = 2,
        owner_subject: str | None = None,
    ) -> SessionMetadata: ...

    def get(
        self,
        session_id: str,
        owner_subject: str | None = None,
    ) -> SessionMetadata | None: ...

    def delete(
        self,
        session_id: str,
        owner_subject: str | None = None,
    ) -> bool: ...


class SessionRepositoryError(RuntimeError):
    pass


class SessionOwnershipError(SessionRepositoryError):
    pass
