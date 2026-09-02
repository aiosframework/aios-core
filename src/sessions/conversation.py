from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from src.sessions.base import SessionMetadata


@dataclass(frozen=True)
class StoredMessage:
    id: int
    session_id: str
    role: str
    content: str
    created_at: datetime


class ConversationRepository(Protocol):
    def persist_turn(
        self,
        session_id: str,
        profile: str,
        user_content: str,
        assistant_content: str,
        owner_subject: str | None = None,
    ) -> SessionMetadata: ...

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
        owner_subject: str | None = None,
    ) -> list[StoredMessage]: ...
