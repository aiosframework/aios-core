from collections.abc import Mapping
from typing import Any

import psycopg
from psycopg.rows import dict_row

from src.sessions.base import (
    SessionMetadata,
    SessionOwnershipError,
    SessionRepositoryError,
)
from src.sessions.conversation import StoredMessage


class PostgresConversationRepository:
    def __init__(
        self,
        host: str,
        port: int,
        dbname: str,
        user: str,
        password: str,
        connect_timeout: int = 2,
    ):
        self._connection_kwargs = {
            "host": host,
            "port": port,
            "dbname": dbname,
            "user": user,
            "password": password,
            "connect_timeout": connect_timeout,
        }

    @staticmethod
    def _normalize_session_id(
        session_id: str,
    ) -> str:
        normalized = session_id.strip()

        if not normalized:
            raise ValueError("session_id must not be empty.")

        return normalized

    @staticmethod
    def _normalize_profile(
        profile: str,
    ) -> str:
        normalized = profile.strip()

        if not normalized:
            raise ValueError("profile must not be empty.")

        return normalized

    @staticmethod
    def _to_metadata(
        row: Mapping[str, Any],
    ) -> SessionMetadata:
        return SessionMetadata(
            session_id=str(row["session_id"]),
            profile=str(row["profile"]),
            message_count=int(row["message_count"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            owner_subject=(None if row.get("owner_subject") is None else str(row["owner_subject"])),
        )

    @staticmethod
    def _to_message(
        row: Mapping[str, Any],
    ) -> StoredMessage:
        return StoredMessage(
            id=int(row["id"]),
            session_id=str(row["session_id"]),
            role=str(row["role"]),
            content=str(row["content"]),
            created_at=row["created_at"],
        )

    def persist_turn(
        self,
        session_id: str,
        profile: str,
        user_content: str,
        assistant_content: str,
        owner_subject: str | None = None,
    ) -> SessionMetadata:
        normalized_session_id = self._normalize_session_id(session_id)
        normalized_profile = self._normalize_profile(profile)

        normalized_owner_subject = None if owner_subject is None else owner_subject.strip()

        if owner_subject is not None and not normalized_owner_subject:
            raise ValueError("owner_subject must not be empty.")

        if normalized_owner_subject is None:
            session_query = """
                INSERT INTO aios_sessions (
                    session_id,
                    profile,
                    message_count
                )
                VALUES (%s, %s, 2)
                ON CONFLICT (session_id) DO UPDATE
                SET
                    profile = EXCLUDED.profile,
                    message_count =
                        aios_sessions.message_count + 2,
                    updated_at = CURRENT_TIMESTAMP
                RETURNING
                    session_id,
                    profile,
                    message_count,
                    created_at,
                    updated_at,
                    owner_subject
            """
            session_params = (
                normalized_session_id,
                normalized_profile,
            )
        else:
            session_query = """
                INSERT INTO aios_sessions (
                    session_id,
                    profile,
                    message_count,
                    owner_subject
                )
                VALUES (%s, %s, 2, %s)
                ON CONFLICT (session_id) DO UPDATE
                SET
                    profile = EXCLUDED.profile,
                    message_count =
                        aios_sessions.message_count + 2,
                    updated_at = CURRENT_TIMESTAMP
                WHERE
                    aios_sessions.owner_subject
                    = EXCLUDED.owner_subject
                RETURNING
                    session_id,
                    profile,
                    message_count,
                    created_at,
                    updated_at,
                    owner_subject
            """
            session_params = (
                normalized_session_id,
                normalized_profile,
                normalized_owner_subject,
            )

        messages_query = """
            INSERT INTO aios_messages (
                session_id,
                role,
                content
            )
            VALUES
                (%s, 'user', %s),
                (%s, 'assistant', %s)
        """

        try:
            with (
                psycopg.connect(**self._connection_kwargs) as connection,
                connection.cursor(row_factory=dict_row) as cursor,
            ):
                cursor.execute(
                    session_query,
                    session_params,
                )
                row = cursor.fetchone()

                if row is None:
                    if normalized_owner_subject is not None:
                        raise SessionOwnershipError(
                            "Session is not owned by the authenticated principal."
                        )

                    raise SessionRepositoryError("PostgreSQL did not return session metadata.")

                cursor.execute(
                    messages_query,
                    (
                        normalized_session_id,
                        user_content,
                        normalized_session_id,
                        assistant_content,
                    ),
                )
        except psycopg.Error as exc:
            raise SessionRepositoryError(
                "PostgreSQL conversation repository operation failed."
            ) from exc

        return self._to_metadata(row)

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
        owner_subject: str | None = None,
    ) -> list[StoredMessage]:
        normalized_session_id = self._normalize_session_id(session_id)

        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        normalized_owner_subject = None if owner_subject is None else owner_subject.strip()

        if owner_subject is not None and not normalized_owner_subject:
            raise ValueError("owner_subject must not be empty.")

        if normalized_owner_subject is None:
            query = """
                SELECT
                    id,
                    session_id,
                    role,
                    content,
                    created_at
                FROM (
                    SELECT
                        id,
                        session_id,
                        role,
                        content,
                        created_at
                    FROM aios_messages
                    WHERE session_id = %s
                    ORDER BY id DESC
                    LIMIT %s
                ) AS recent_messages
                ORDER BY id ASC
            """
            params = (
                normalized_session_id,
                limit,
            )
        else:
            query = """
                SELECT
                    id,
                    session_id,
                    role,
                    content,
                    created_at
                FROM (
                    SELECT
                        messages.id,
                        messages.session_id,
                        messages.role,
                        messages.content,
                        messages.created_at
                    FROM aios_messages AS messages
                    INNER JOIN aios_sessions AS sessions
                        ON sessions.session_id =
                            messages.session_id
                    WHERE messages.session_id = %s
                      AND sessions.owner_subject = %s
                    ORDER BY messages.id DESC
                    LIMIT %s
                ) AS recent_messages
                ORDER BY id ASC
            """
            params = (
                normalized_session_id,
                normalized_owner_subject,
                limit,
            )

        try:
            with (
                psycopg.connect(**self._connection_kwargs) as connection,
                connection.cursor(row_factory=dict_row) as cursor,
            ):
                cursor.execute(
                    query,
                    params,
                )
                rows = cursor.fetchall()
        except psycopg.Error as exc:
            raise SessionRepositoryError(
                "PostgreSQL conversation repository operation failed."
            ) from exc

        return [self._to_message(row) for row in rows]
