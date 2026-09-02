from collections.abc import Mapping
from typing import Any

import psycopg
from psycopg.rows import dict_row

from src.sessions.base import (
    SessionMetadata,
    SessionOwnershipError,
    SessionRepositoryError,
)


class PostgresSessionRepository:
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

    def record_turn(
        self,
        session_id: str,
        profile: str,
        message_increment: int = 2,
        owner_subject: str | None = None,
    ) -> SessionMetadata:
        normalized_session_id = self._normalize_session_id(session_id)
        normalized_profile = self._normalize_profile(profile)

        if message_increment <= 0:
            raise ValueError("message_increment must be greater than zero.")

        normalized_owner_subject = None if owner_subject is None else owner_subject.strip()

        if owner_subject is not None and not normalized_owner_subject:
            raise ValueError("owner_subject must not be empty.")

        if normalized_owner_subject is None:
            query = """
                INSERT INTO aios_sessions (
                    session_id,
                    profile,
                    message_count
                )
                VALUES (%s, %s, %s)
                ON CONFLICT (session_id) DO UPDATE
                SET
                    profile = EXCLUDED.profile,
                    message_count =
                        aios_sessions.message_count
                        + EXCLUDED.message_count,
                    updated_at = CURRENT_TIMESTAMP
                RETURNING
                    session_id,
                    profile,
                    message_count,
                    created_at,
                    updated_at,
                    owner_subject
            """
            params = (
                normalized_session_id,
                normalized_profile,
                message_increment,
            )
        else:
            query = """
                INSERT INTO aios_sessions (
                    session_id,
                    profile,
                    message_count,
                    owner_subject
                )
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (session_id) DO UPDATE
                SET
                    profile = EXCLUDED.profile,
                    message_count =
                        aios_sessions.message_count
                        + EXCLUDED.message_count,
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
            params = (
                normalized_session_id,
                normalized_profile,
                message_increment,
                normalized_owner_subject,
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
                row = cursor.fetchone()
        except psycopg.Error as exc:
            raise SessionRepositoryError("PostgreSQL session repository operation failed.") from exc

        if row is None:
            if normalized_owner_subject is not None:
                raise SessionOwnershipError("Session is not owned by the authenticated principal.")

            raise SessionRepositoryError("PostgreSQL did not return session metadata.")

        return self._to_metadata(row)

    def get(
        self,
        session_id: str,
        owner_subject: str | None = None,
    ) -> SessionMetadata | None:
        normalized_session_id = self._normalize_session_id(session_id)

        normalized_owner_subject = None if owner_subject is None else owner_subject.strip()

        if owner_subject is not None and not normalized_owner_subject:
            raise ValueError("owner_subject must not be empty.")

        if normalized_owner_subject is None:
            query = """
                SELECT
                    session_id,
                    profile,
                    message_count,
                    created_at,
                    updated_at,
                    owner_subject
                FROM aios_sessions
                WHERE session_id = %s
            """
            params = (normalized_session_id,)
        else:
            query = """
                SELECT
                    session_id,
                    profile,
                    message_count,
                    created_at,
                    updated_at,
                    owner_subject
                FROM aios_sessions
                WHERE session_id = %s
                  AND owner_subject = %s
            """
            params = (
                normalized_session_id,
                normalized_owner_subject,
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
                row = cursor.fetchone()
        except psycopg.Error as exc:
            raise SessionRepositoryError("PostgreSQL session repository operation failed.") from exc

        if row is None:
            return None

        return self._to_metadata(row)

    def delete(
        self,
        session_id: str,
        owner_subject: str | None = None,
    ) -> bool:
        normalized_session_id = self._normalize_session_id(session_id)

        normalized_owner_subject = None if owner_subject is None else owner_subject.strip()

        if owner_subject is not None and not normalized_owner_subject:
            raise ValueError("owner_subject must not be empty.")

        if normalized_owner_subject is None:
            query = """
                DELETE FROM aios_sessions
                WHERE session_id = %s
                RETURNING session_id
            """
            params = (normalized_session_id,)
        else:
            query = """
                DELETE FROM aios_sessions
                WHERE session_id = %s
                  AND owner_subject = %s
                RETURNING session_id
            """
            params = (
                normalized_session_id,
                normalized_owner_subject,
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
                return cursor.fetchone() is not None
        except psycopg.Error as exc:
            raise SessionRepositoryError("PostgreSQL session repository operation failed.") from exc
