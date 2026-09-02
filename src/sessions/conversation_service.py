from hashlib import sha256

from src.memory.base import (
    MemoryMessage,
    MemoryStore,
    MemoryStoreError,
)
from src.sessions.base import (
    SessionOwnershipError,
    SessionRepository,
    SessionRepositoryError,
)
from src.sessions.conversation import ConversationRepository


class ConversationServiceError(RuntimeError):
    pass


class ConversationOwnershipError(ConversationServiceError):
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
            raise ValueError("max_messages must be greater than zero.")

        self.memory_store = memory_store
        self.conversation_repository = conversation_repository
        self.session_repository = session_repository
        self.max_messages = max_messages

    @staticmethod
    def _normalize_owner_subject(
        owner_subject: str | None,
    ) -> str | None:
        if owner_subject is None:
            return None

        normalized = owner_subject.strip()

        if not normalized:
            raise ConversationServiceError("owner_subject must not be empty.")

        return normalized

    @staticmethod
    def _cache_session_id(
        session_id: str,
        owner_subject: str | None,
    ) -> str:
        if owner_subject is None:
            return session_id

        owner_digest = sha256(owner_subject.encode("utf-8")).hexdigest()

        return f"{owner_digest}:{session_id}"

    def _owned_session_exists(
        self,
        session_id: str,
        owner_subject: str,
    ) -> bool:
        try:
            owned_session = self.session_repository.get(
                session_id,
                owner_subject=owner_subject,
            )

            if owned_session is not None:
                return True

            existing_session = self.session_repository.get(session_id)
        except SessionRepositoryError as exc:
            raise ConversationServiceError(str(exc)) from exc

        if existing_session is not None:
            raise ConversationOwnershipError("Session access is not authorized.")

        return False

    def load_history(
        self,
        session_id: str,
        owner_subject: str | None = None,
    ) -> list[MemoryMessage]:
        normalized_owner = self._normalize_owner_subject(owner_subject)

        if normalized_owner is not None:
            session_exists = self._owned_session_exists(
                session_id,
                normalized_owner,
            )

            if not session_exists:
                return []

        cache_session_id = self._cache_session_id(
            session_id,
            normalized_owner,
        )

        try:
            cached_history = self.memory_store.get_messages(
                cache_session_id,
                limit=self.max_messages,
            )
        except MemoryStoreError:
            cached_history = []

        try:
            if normalized_owner is None:
                persistent_messages = self.conversation_repository.get_messages(
                    session_id,
                    limit=self.max_messages,
                )
            else:
                persistent_messages = self.conversation_repository.get_messages(
                    session_id,
                    limit=self.max_messages,
                    owner_subject=(normalized_owner),
                )
        except SessionRepositoryError as exc:
            raise ConversationServiceError(str(exc)) from exc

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
                    cache_session_id,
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
        owner_subject: str | None = None,
    ) -> None:
        normalized_owner = self._normalize_owner_subject(owner_subject)

        try:
            if normalized_owner is None:
                self.conversation_repository.persist_turn(
                    session_id=session_id,
                    profile=profile,
                    user_content=user_content,
                    assistant_content=(assistant_content),
                )
            else:
                self.conversation_repository.persist_turn(
                    session_id=session_id,
                    profile=profile,
                    user_content=user_content,
                    assistant_content=(assistant_content),
                    owner_subject=(normalized_owner),
                )
        except SessionOwnershipError as exc:
            raise ConversationOwnershipError("Session access is not authorized.") from exc
        except SessionRepositoryError as exc:
            raise ConversationServiceError(str(exc)) from exc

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
        ][-self.max_messages :]

        cache_session_id = self._cache_session_id(
            session_id,
            normalized_owner,
        )

        try:
            self.memory_store.replace_messages(
                cache_session_id,
                updated_history,
            )
        except MemoryStoreError:
            pass

    def get_messages(
        self,
        session_id: str,
        owner_subject: str | None = None,
    ) -> list[MemoryMessage]:
        return self.load_history(
            session_id,
            owner_subject=owner_subject,
        )

    def clear_session(
        self,
        session_id: str,
        owner_subject: str | None = None,
    ) -> None:
        normalized_owner = self._normalize_owner_subject(owner_subject)

        if normalized_owner is not None:
            session_exists = self._owned_session_exists(
                session_id,
                normalized_owner,
            )

            if not session_exists:
                return

        try:
            if normalized_owner is None:
                deleted = self.session_repository.delete(session_id)
            else:
                deleted = self.session_repository.delete(
                    session_id,
                    owner_subject=(normalized_owner),
                )
        except SessionRepositoryError as exc:
            raise ConversationServiceError(str(exc)) from exc

        if not deleted:
            return

        cache_session_id = self._cache_session_id(
            session_id,
            normalized_owner,
        )

        try:
            self.memory_store.clear(cache_session_id)
        except MemoryStoreError:
            pass
