from src.memory.base import (
    MemoryMessage,
    MemoryStore,
    MemoryStoreError,
)
from src.sessions.base import (
    SessionRepository,
    SessionRepositoryError,
)
from src.sessions.conversation import ConversationRepository


class ConversationServiceError(RuntimeError):
    pass


class ConversationService:
    def __init__(
        self,
        memory_store: MemoryStore,
        conversation_repository: ConversationRepository,
        session_repository: SessionRepository,
        max_messages: int = 20,
    ):
        if max_messages <= 0:
            raise ValueError(
                "max_messages must be greater than zero."
            )

        self.memory_store = memory_store
        self.conversation_repository = (
            conversation_repository
        )
        self.session_repository = session_repository
        self.max_messages = max_messages

    def load_history(
        self,
        session_id: str,
    ) -> list[MemoryMessage]:
        try:
            cached_history = self.memory_store.get_messages(
                session_id,
                limit=self.max_messages,
            )
        except MemoryStoreError:
            cached_history = []

        try:
            persistent_messages = (
                self.conversation_repository.get_messages(
                    session_id,
                    limit=self.max_messages,
                )
            )
        except SessionRepositoryError as exc:
            raise ConversationServiceError(
                str(exc)
            ) from exc

        persistent_history = [
            MemoryMessage(
                role=message.role,
                content=message.content,
            )
            for message in persistent_messages
        ]

        if cached_history != persistent_history:
            try:
                self.memory_store.replace_messages(
                    session_id,
                    persistent_history,
                )
            except MemoryStoreError:
                pass

        return persistent_history

    def persist_turn(
        self,
        session_id: str,
        profile: str,
        user_content: str,
        assistant_content: str,
        history: list[MemoryMessage],
    ) -> None:
        try:
            self.conversation_repository.persist_turn(
                session_id=session_id,
                profile=profile,
                user_content=user_content,
                assistant_content=assistant_content,
            )
        except SessionRepositoryError as exc:
            raise ConversationServiceError(
                str(exc)
            ) from exc

        updated_history = [
            *history,
            MemoryMessage(
                role="user",
                content=user_content,
            ),
            MemoryMessage(
                role="assistant",
                content=assistant_content,
            ),
        ][-self.max_messages:]

        try:
            self.memory_store.replace_messages(
                session_id,
                updated_history,
            )
        except MemoryStoreError:
            pass

    def get_messages(
        self,
        session_id: str,
    ) -> list[MemoryMessage]:
        return self.load_history(session_id)

    def clear_session(
        self,
        session_id: str,
    ) -> None:
        try:
            self.session_repository.delete(
                session_id
            )
        except SessionRepositoryError as exc:
            raise ConversationServiceError(
                str(exc)
            ) from exc

        try:
            self.memory_store.clear(session_id)
        except MemoryStoreError:
            pass
