from collections.abc import Mapping
from typing import Any
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row

from src.approvals.base import (
    ApprovalAuditRecord,
    ApprovalAuditStatus,
    ApprovalConsumptionError,
    ApprovalDecisionError,
    ApprovalRecord,
    ApprovalRepositoryError,
    ApprovalStatus,
    ApprovalValidationError,
    fingerprint_tool_arguments,
)


class PostgresApprovalRepository:
    def __init__(
        self,
        host: str,
        port: int,
        dbname: str,
        user: str,
        password: str,
        connect_timeout: int = 2,
        ttl_seconds: int = 900,
    ):
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(
                ttl_seconds,
                int,
            )
            or ttl_seconds <= 0
        ):
            raise ApprovalValidationError("ttl_seconds must be greater than zero.")

        self._ttl_seconds = ttl_seconds

        self._connection_kwargs = {
            "host": host,
            "port": port,
            "dbname": dbname,
            "user": user,
            "password": password,
            "connect_timeout": (connect_timeout),
        }

    @staticmethod
    def _normalize_subject(
        subject: str,
        *,
        field_name: str,
    ) -> str:
        if not isinstance(subject, str):
            raise ApprovalValidationError(f"{field_name} must be a string.")

        normalized = subject.strip()

        if not normalized:
            raise ApprovalValidationError(f"{field_name} must not be empty.")

        return normalized

    @staticmethod
    def _normalize_tool_name(
        tool_name: str,
    ) -> str:
        if not isinstance(
            tool_name,
            str,
        ):
            raise ApprovalValidationError("tool_name must be a string.")

        normalized = tool_name.strip().lower()

        if not normalized:
            raise ApprovalValidationError("tool_name must not be empty.")

        return normalized

    @staticmethod
    def _normalize_session_id(
        session_id: str | None,
    ) -> str | None:
        if session_id is None:
            return None

        if not isinstance(
            session_id,
            str,
        ):
            raise ApprovalValidationError("session_id must be a string.")

        normalized = session_id.strip()

        if not normalized:
            raise ApprovalValidationError("session_id must not be empty.")

        return normalized

    @staticmethod
    def _normalize_approval_id(
        approval_id: str,
    ) -> str:
        if not isinstance(
            approval_id,
            str,
        ):
            raise ApprovalValidationError("approval_id must be a string.")

        try:
            return str(UUID(approval_id.strip()))
        except (
            AttributeError,
            ValueError,
        ) as exc:
            raise ApprovalValidationError("approval_id must be a valid UUID.") from exc

    @staticmethod
    def _to_record(
        row: Mapping[str, Any],
    ) -> ApprovalRecord:
        return ApprovalRecord(
            approval_id=str(row["approval_id"]),
            execution_id=str(row["execution_id"]),
            requester_subject=str(row["requester_subject"]),
            tool_name=str(row["tool_name"]),
            arguments_sha256=str(row["arguments_sha256"]),
            session_id=(None if row.get("session_id") is None else str(row["session_id"])),
            status=ApprovalStatus(str(row["status"])),
            decided_by_subject=(
                None if row.get("decided_by_subject") is None else str(row["decided_by_subject"])
            ),
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            decided_at=row.get("decided_at"),
            consumed_at=row.get("consumed_at"),
        )

    @staticmethod
    def _returning_columns() -> str:
        return """
            approval_id,
            execution_id,
            requester_subject,
            tool_name,
            arguments_sha256,
            session_id,
            status,
            decided_by_subject,
            created_at,
            expires_at,
            decided_at,
            consumed_at
        """

    @staticmethod
    def _to_audit_record(
        row: Mapping[str, Any],
    ) -> ApprovalAuditRecord:
        return ApprovalAuditRecord(
            approval_id=str(row["approval_id"]),
            requester_subject=str(row["requester_subject"]),
            tool_name=str(row["tool_name"]),
            session_id=(None if row.get("session_id") is None else str(row["session_id"])),
            status=ApprovalAuditStatus(str(row["effective_status"])),
            decided_by_subject=(
                None if row.get("decided_by_subject") is None else str(row["decided_by_subject"])
            ),
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            decided_at=row.get("decided_at"),
            consumed_at=row.get("consumed_at"),
        )

    def list_recent(
        self,
        *,
        limit: int = 50,
    ) -> list[ApprovalAuditRecord]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 200:
            raise ApprovalValidationError("limit must be between 1 and 200.")

        query = """
            SELECT
                approval_id,
                requester_subject,
                tool_name,
                session_id,
                CASE
                    WHEN status IN (
                        'pending',
                        'approved'
                    )
                    AND expires_at
                        <= CURRENT_TIMESTAMP
                    THEN 'expired'
                    ELSE status
                END AS effective_status,
                decided_by_subject,
                created_at,
                expires_at,
                decided_at,
                consumed_at
            FROM aios_tool_approvals
            ORDER BY
                created_at DESC,
                approval_id DESC
            LIMIT %s
        """

        try:
            with (
                psycopg.connect(**self._connection_kwargs) as connection,
                connection.cursor(row_factory=dict_row) as cursor,
            ):
                cursor.execute(
                    query,
                    (limit,),
                )

                rows = cursor.fetchall()
        except psycopg.Error as exc:
            raise ApprovalRepositoryError(
                "PostgreSQL approval repository operation failed."
            ) from exc

        return [self._to_audit_record(row) for row in rows]

    def count_purge_eligible(
        self,
        *,
        retention_seconds: int,
    ) -> int:
        if (
            isinstance(
                retention_seconds,
                bool,
            )
            or not isinstance(
                retention_seconds,
                int,
            )
            or retention_seconds <= 0
        ):
            raise ApprovalValidationError("retention_seconds must be greater than zero.")

        query = """
            SELECT
                COUNT(*)
            FROM
                aios_tool_approvals
            WHERE
                (
                    status = 'consumed'
                    AND consumed_at
                        IS NOT NULL
                    AND consumed_at
                        <= CURRENT_TIMESTAMP
                        - (
                            %s
                            * INTERVAL '1 second'
                        )
                )
                OR
                (
                    status = 'rejected'
                    AND decided_at
                        IS NOT NULL
                    AND decided_at
                        <= CURRENT_TIMESTAMP
                        - (
                            %s
                            * INTERVAL '1 second'
                        )
                )
                OR
                (
                    status IN (
                        'pending',
                        'approved'
                    )
                    AND expires_at
                        <= CURRENT_TIMESTAMP
                        - (
                            %s
                            * INTERVAL '1 second'
                        )
                )
        """

        try:
            with (
                psycopg.connect(**self._connection_kwargs) as connection,
                connection.cursor() as cursor,
            ):
                cursor.execute(
                    query,
                    (
                        retention_seconds,
                        retention_seconds,
                        retention_seconds,
                    ),
                )

                row = cursor.fetchone()
        except psycopg.Error as exc:
            raise ApprovalRepositoryError(
                "PostgreSQL approval repository operation failed."
            ) from exc

        if (
            row is None
            or len(row) != 1
            or isinstance(row[0], bool)
            or not isinstance(row[0], int)
            or row[0] < 0
        ):
            raise ApprovalRepositoryError("PostgreSQL approval repository operation failed.")

        return row[0]

    def purge_terminal(
        self,
        *,
        retention_seconds: int,
    ) -> int:
        if (
            isinstance(
                retention_seconds,
                bool,
            )
            or not isinstance(
                retention_seconds,
                int,
            )
            or retention_seconds <= 0
        ):
            raise ApprovalValidationError("retention_seconds must be greater than zero.")

        query = """
            DELETE FROM aios_tool_approvals
            WHERE
                (
                    status = 'consumed'
                    AND consumed_at
                        IS NOT NULL
                    AND consumed_at
                        <= CURRENT_TIMESTAMP
                        - (
                            %s
                            * INTERVAL '1 second'
                        )
                )
                OR
                (
                    status = 'rejected'
                    AND decided_at
                        IS NOT NULL
                    AND decided_at
                        <= CURRENT_TIMESTAMP
                        - (
                            %s
                            * INTERVAL '1 second'
                        )
                )
                OR
                (
                    status IN (
                        'pending',
                        'approved'
                    )
                    AND expires_at
                        <= CURRENT_TIMESTAMP
                        - (
                            %s
                            * INTERVAL '1 second'
                        )
                )
            RETURNING approval_id
        """

        try:
            with (
                psycopg.connect(**self._connection_kwargs) as connection,
                connection.cursor(row_factory=dict_row) as cursor,
            ):
                cursor.execute(
                    query,
                    (
                        retention_seconds,
                        retention_seconds,
                        retention_seconds,
                    ),
                )

                rows = cursor.fetchall()
        except psycopg.Error as exc:
            raise ApprovalRepositoryError(
                "PostgreSQL approval repository operation failed."
            ) from exc

        return len(rows)

    def create(
        self,
        *,
        requester_subject: str,
        tool_name: str,
        arguments: Mapping[
            str,
            object,
        ],
        session_id: str | None = None,
    ) -> ApprovalRecord:
        subject = self._normalize_subject(
            requester_subject,
            field_name=("requester_subject"),
        )

        normalized_tool = self._normalize_tool_name(tool_name)

        normalized_session = self._normalize_session_id(session_id)

        fingerprint = fingerprint_tool_arguments(arguments)

        approval_id = str(uuid4())

        query = f"""
            INSERT INTO
                aios_tool_approvals (
                    approval_id,
                    requester_subject,
                    tool_name,
                    arguments_sha256,
                    session_id,
                    status,
                    expires_at
                )
            VALUES (
                %s,
                %s,
                %s,
                %s,
                %s,
                'pending',
                CURRENT_TIMESTAMP
                    + (
                        %s
                        * INTERVAL '1 second'
                    )
            )
            RETURNING
                {self._returning_columns()}
        """

        params = (
            approval_id,
            subject,
            normalized_tool,
            fingerprint,
            normalized_session,
            self._ttl_seconds,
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
            raise ApprovalRepositoryError(
                "PostgreSQL approval repository operation failed."
            ) from exc

        if row is None:
            raise ApprovalRepositoryError("PostgreSQL did not return approval metadata.")

        return self._to_record(row)

    def _decide(
        self,
        *,
        approval_id: str,
        decided_by_subject: str,
        status: ApprovalStatus,
    ) -> ApprovalRecord:
        normalized_id = self._normalize_approval_id(approval_id)

        decided_by = self._normalize_subject(
            decided_by_subject,
            field_name=("decided_by_subject"),
        )

        if status not in {
            ApprovalStatus.APPROVED,
            ApprovalStatus.REJECTED,
        }:
            raise ApprovalValidationError("decision status must be approved or rejected.")

        query = f"""
            UPDATE aios_tool_approvals
            SET
                status = %s,
                decided_by_subject = %s,
                decided_at =
                    CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'pending'
              AND expires_at
                  > CURRENT_TIMESTAMP
            RETURNING
                {self._returning_columns()}
        """

        try:
            with (
                psycopg.connect(**self._connection_kwargs) as connection,
                connection.cursor(row_factory=dict_row) as cursor,
            ):
                cursor.execute(
                    query,
                    (
                        status.value,
                        decided_by,
                        normalized_id,
                    ),
                )

                row = cursor.fetchone()
        except psycopg.Error as exc:
            raise ApprovalRepositoryError(
                "PostgreSQL approval repository operation failed."
            ) from exc

        if row is None:
            raise ApprovalDecisionError("Approval decision is not available.")

        return self._to_record(row)

    def approve(
        self,
        *,
        approval_id: str,
        decided_by_subject: str,
    ) -> ApprovalRecord:
        return self._decide(
            approval_id=approval_id,
            decided_by_subject=(decided_by_subject),
            status=(ApprovalStatus.APPROVED),
        )

    def reject(
        self,
        *,
        approval_id: str,
        decided_by_subject: str,
    ) -> ApprovalRecord:
        return self._decide(
            approval_id=approval_id,
            decided_by_subject=(decided_by_subject),
            status=(ApprovalStatus.REJECTED),
        )

    def consume(
        self,
        *,
        approval_id: str,
        requester_subject: str,
        tool_name: str,
        arguments: Mapping[
            str,
            object,
        ],
        session_id: str | None = None,
    ) -> ApprovalRecord:
        normalized_id = self._normalize_approval_id(approval_id)

        subject = self._normalize_subject(
            requester_subject,
            field_name=("requester_subject"),
        )

        normalized_tool = self._normalize_tool_name(tool_name)

        normalized_session = self._normalize_session_id(session_id)

        fingerprint = fingerprint_tool_arguments(arguments)

        query = f"""
            UPDATE aios_tool_approvals
            SET
                status = 'consumed',
                consumed_at =
                    CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'approved'
              AND expires_at
                  > CURRENT_TIMESTAMP
              AND requester_subject = %s
              AND tool_name = %s
              AND arguments_sha256 = %s
              AND session_id
                  IS NOT DISTINCT FROM %s
            RETURNING
                {self._returning_columns()}
        """

        try:
            with (
                psycopg.connect(**self._connection_kwargs) as connection,
                connection.cursor(row_factory=dict_row) as cursor,
            ):
                cursor.execute(
                    query,
                    (
                        normalized_id,
                        subject,
                        normalized_tool,
                        fingerprint,
                        normalized_session,
                    ),
                )

                row = cursor.fetchone()
        except psycopg.Error as exc:
            raise ApprovalRepositoryError(
                "PostgreSQL approval repository operation failed."
            ) from exc

        if row is None:
            raise ApprovalConsumptionError("Approval is not consumable.")

        return self._to_record(row)
