import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import (
    Any,
)
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from src.agents.observability import (
    AgentExecutionEvent,
    AgentExecutionObserver,
)
from src.tools.observability import (
    ToolExecutionEvent,
    ToolExecutionObserver,
)

logger = logging.getLogger(__name__)


class ExecutionAuditRepositoryError(RuntimeError):
    pass


class ExecutionAuditValidationError(ValueError):
    pass


@dataclass(frozen=True)
class ExecutionAuditRecord:
    execution_id: str
    component: str
    component_name: str
    outcome: str
    duration_ms: float
    error_type: str | None
    policy_decision: str | None
    policy_source: str | None
    created_at: datetime


class PostgresExecutionAuditRepository:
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
            "connect_timeout": (connect_timeout),
        }

    @staticmethod
    def _text(
        value: str,
        *,
        field_name: str,
        max_length: int,
    ) -> str:
        if (
            not isinstance(
                value,
                str,
            )
            or not value.strip()
        ):
            raise (ExecutionAuditValidationError(f"{field_name} is invalid."))

        normalized = value.strip()

        if len(normalized) > max_length:
            raise (ExecutionAuditValidationError(f"{field_name} is invalid."))

        if any(ord(character) < 32 for character in normalized):
            raise (ExecutionAuditValidationError(f"{field_name} is invalid."))

        return normalized

    @classmethod
    def _optional_text(
        cls,
        value: str | None,
        *,
        field_name: str,
        max_length: int,
    ) -> str | None:
        if value is None:
            return None

        return cls._text(
            value,
            field_name=field_name,
            max_length=max_length,
        )

    @staticmethod
    def _execution_id(
        value: str,
    ) -> str:
        if not isinstance(
            value,
            str,
        ):
            raise (ExecutionAuditValidationError("execution_id is invalid."))

        try:
            parsed = UUID(value.strip())
        except (
            AttributeError,
            ValueError,
        ) as exc:
            raise (ExecutionAuditValidationError("execution_id is invalid.")) from exc

        return str(parsed)

    @staticmethod
    def _duration(
        value: float,
    ) -> float:
        if isinstance(
            value,
            bool,
        ) or not isinstance(
            value,
            (
                int,
                float,
            ),
        ):
            raise (ExecutionAuditValidationError("duration_ms is invalid."))

        duration = float(value)

        if not math.isfinite(duration) or duration < 0:
            raise (ExecutionAuditValidationError("duration_ms is invalid."))

        return duration

    @staticmethod
    def _session_present(
        value: bool,
    ) -> bool:
        if not isinstance(
            value,
            bool,
        ):
            raise (ExecutionAuditValidationError("session_present is invalid."))

        return value

    def _record(
        self,
        *,
        execution_id: str,
        component: str,
        component_name: str,
        outcome: str,
        duration_ms: float,
        error_type: str | None,
        session_present: bool,
        policy_decision: str | None,
        policy_source: str | None,
    ) -> None:
        normalized_execution_id = self._execution_id(execution_id)

        normalized_component = self._text(
            component,
            field_name="component",
            max_length=16,
        )

        normalized_name = self._text(
            component_name,
            field_name="component_name",
            max_length=128,
        )

        normalized_outcome = self._text(
            outcome,
            field_name="outcome",
            max_length=32,
        )

        normalized_error = self._optional_text(
            error_type,
            field_name="error_type",
            max_length=128,
        )

        normalized_policy_decision = self._optional_text(
            policy_decision,
            field_name=("policy_decision"),
            max_length=64,
        )

        normalized_policy_source = self._optional_text(
            policy_source,
            field_name=("policy_source"),
            max_length=64,
        )

        duration = self._duration(duration_ms)

        session_flag = self._session_present(session_present)

        if normalized_component not in {
            "agent",
            "tool",
        }:
            raise (ExecutionAuditValidationError("component is invalid."))

        if normalized_component == "agent":
            allowed_outcomes = {
                "succeeded",
                "approval_required",
                "failed",
            }

            if normalized_policy_decision is not None or normalized_policy_source is not None:
                raise (ExecutionAuditValidationError("agent policy metadata is invalid."))
        else:
            allowed_outcomes = {
                "succeeded",
                "failed",
            }

        if normalized_outcome not in allowed_outcomes:
            raise (ExecutionAuditValidationError("outcome is invalid."))

        query = """
            INSERT INTO
                aios_execution_events (
                    execution_id,
                    component,
                    component_name,
                    outcome,
                    duration_ms,
                    error_type,
                    session_present,
                    policy_decision,
                    policy_source
                )
            VALUES (
                %s,
                %s,
                %s,
                %s,
                %s,
                %s,
                %s,
                %s,
                %s
            )
        """

        params = (
            normalized_execution_id,
            normalized_component,
            normalized_name,
            normalized_outcome,
            duration,
            normalized_error,
            session_flag,
            normalized_policy_decision,
            normalized_policy_source,
        )

        try:
            with (
                psycopg.connect(**self._connection_kwargs) as connection,
                connection.cursor() as cursor,
            ):
                cursor.execute(
                    query,
                    params,
                )
        except psycopg.Error as exc:
            raise (
                ExecutionAuditRepositoryError("PostgreSQL execution audit operation failed.")
            ) from exc

    def record_agent(
        self,
        event: AgentExecutionEvent,
    ) -> None:
        self._record(
            execution_id=(event.execution_id),
            component="agent",
            component_name=(event.agent_name),
            outcome=event.outcome,
            duration_ms=(event.duration_ms),
            error_type=(event.error_type),
            session_present=(event.session_present),
            policy_decision=None,
            policy_source=None,
        )

    def record_tool(
        self,
        event: ToolExecutionEvent,
    ) -> None:
        self._record(
            execution_id=(event.execution_id),
            component="tool",
            component_name=(event.tool_name),
            outcome=("succeeded" if event.success else "failed"),
            duration_ms=(event.duration_ms),
            error_type=(event.error_type),
            session_present=(event.session_present),
            policy_decision=(event.policy_decision),
            policy_source=(event.policy_source),
        )

    @classmethod
    def _to_audit_record(
        cls,
        row: Mapping[str, Any],
    ) -> ExecutionAuditRecord:
        try:
            execution_id = cls._execution_id(str(row["execution_id"]))

            component = cls._text(
                str(row["component"]),
                field_name="component",
                max_length=16,
            )

            if component not in {
                "agent",
                "tool",
            }:
                raise (ExecutionAuditValidationError("component is invalid."))

            component_name = cls._text(
                str(row["component_name"]),
                field_name=("component_name"),
                max_length=128,
            )

            outcome = cls._text(
                str(row["outcome"]),
                field_name="outcome",
                max_length=32,
            )

            allowed_outcomes = (
                {
                    "succeeded",
                    "approval_required",
                    "failed",
                }
                if component == "agent"
                else {
                    "succeeded",
                    "failed",
                }
            )

            if outcome not in allowed_outcomes:
                raise (ExecutionAuditValidationError("outcome is invalid."))

            duration_ms = cls._duration(row["duration_ms"])

            raw_error = row["error_type"]

            error_type = (
                None
                if raw_error is None
                else cls._optional_text(
                    str(raw_error),
                    field_name=("error_type"),
                    max_length=128,
                )
            )

            raw_decision = row["policy_decision"]

            policy_decision = (
                None
                if raw_decision is None
                else cls._optional_text(
                    str(raw_decision),
                    field_name=("policy_decision"),
                    max_length=64,
                )
            )

            raw_source = row["policy_source"]

            policy_source = (
                None
                if raw_source is None
                else cls._optional_text(
                    str(raw_source),
                    field_name=("policy_source"),
                    max_length=64,
                )
            )

            if component == "agent" and (policy_decision is not None or policy_source is not None):
                raise (ExecutionAuditValidationError("agent policy metadata is invalid."))

            created_at = row["created_at"]

            if (
                not isinstance(
                    created_at,
                    datetime,
                )
                or created_at.tzinfo is None
                or created_at.utcoffset() is None
            ):
                raise (ExecutionAuditValidationError("created_at is invalid."))

        except (
            KeyError,
            TypeError,
            ExecutionAuditValidationError,
        ) as exc:
            raise (
                ExecutionAuditRepositoryError("PostgreSQL execution audit operation failed.")
            ) from exc

        return ExecutionAuditRecord(
            execution_id=execution_id,
            component=component,
            component_name=(component_name),
            outcome=outcome,
            duration_ms=duration_ms,
            error_type=error_type,
            policy_decision=(policy_decision),
            policy_source=(policy_source),
            created_at=created_at,
        )

    def list_recent(
        self,
        *,
        limit: int = 50,
        execution_id: str | None = None,
    ) -> list[ExecutionAuditRecord]:
        if (
            isinstance(
                limit,
                bool,
            )
            or not isinstance(
                limit,
                int,
            )
            or limit < 1
            or limit > 200
        ):
            raise (ExecutionAuditValidationError("limit must be between 1 and 200."))

        normalized_execution_id = None if execution_id is None else self._execution_id(execution_id)

        select = """
            SELECT
                execution_id,
                component,
                component_name,
                outcome,
                duration_ms,
                error_type,
                policy_decision,
                policy_source,
                created_at
            FROM
                aios_execution_events
        """

        if normalized_execution_id is None:
            query = (
                select
                + """
            ORDER BY
                created_at DESC,
                event_id DESC
            LIMIT %s
                """
            )

            params = (limit,)
        else:
            query = (
                select
                + """
            WHERE
                execution_id = %s
            ORDER BY
                created_at DESC,
                event_id DESC
            LIMIT %s
                """
            )

            params = (
                normalized_execution_id,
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
            raise (
                ExecutionAuditRepositoryError("PostgreSQL execution audit operation failed.")
            ) from exc

        return [self._to_audit_record(row) for row in rows]

    def count_cleanup_eligible(
        self,
        *,
        retention_days: int,
    ) -> int:
        if (
            isinstance(
                retention_days,
                bool,
            )
            or not isinstance(
                retention_days,
                int,
            )
            or retention_days < 1
            or retention_days > 3650
        ):
            raise ExecutionAuditValidationError("retention_days must be between 1 and 3650.")

        query = """
            SELECT
                COUNT(*)
            FROM
                aios_execution_events
            WHERE
                created_at
                    < CURRENT_TIMESTAMP
                        - (
                            %s
                            * INTERVAL '1 day'
                        )
        """

        try:
            with (
                psycopg.connect(**self._connection_kwargs) as connection,
                connection.cursor() as cursor,
            ):
                cursor.execute(
                    query,
                    (retention_days,),
                )

                row = cursor.fetchone()
        except psycopg.Error as exc:
            raise ExecutionAuditRepositoryError(
                "PostgreSQL execution audit operation failed."
            ) from exc

        if (
            row is None
            or len(row) != 1
            or isinstance(row[0], bool)
            or not isinstance(row[0], int)
            or row[0] < 0
        ):
            raise ExecutionAuditRepositoryError("PostgreSQL execution audit operation failed.")

        return row[0]

    def cleanup(
        self,
        *,
        retention_days: int,
    ) -> int:
        if (
            isinstance(
                retention_days,
                bool,
            )
            or not isinstance(
                retention_days,
                int,
            )
            or retention_days < 1
            or retention_days > 3650
        ):
            raise (ExecutionAuditValidationError("retention_days must be between 1 and 3650."))

        query = """
            DELETE FROM
                aios_execution_events
            WHERE
                created_at
                < CURRENT_TIMESTAMP
                    - (
                        %s
                        * INTERVAL '1 day'
                    )
        """

        try:
            with (
                psycopg.connect(**self._connection_kwargs) as connection,
                connection.cursor() as cursor,
            ):
                cursor.execute(
                    query,
                    (retention_days,),
                )

                deleted = cursor.rowcount
        except psycopg.Error as exc:
            raise (
                ExecutionAuditRepositoryError("PostgreSQL execution audit cleanup failed.")
            ) from exc

        if (
            not isinstance(
                deleted,
                int,
            )
            or deleted < 0
        ):
            raise (ExecutionAuditRepositoryError("PostgreSQL execution audit cleanup failed."))

        return deleted


class PostgresAgentExecutionObserver:
    def __init__(
        self,
        repository: (PostgresExecutionAuditRepository),
    ):
        self.repository = repository

    def record(
        self,
        event: AgentExecutionEvent,
    ) -> None:
        self.repository.record_agent(event)


class PostgresToolExecutionObserver:
    def __init__(
        self,
        repository: (PostgresExecutionAuditRepository),
    ):
        self.repository = repository

    def record(
        self,
        event: ToolExecutionEvent,
    ) -> None:
        self.repository.record_tool(event)


class CompositeAgentExecutionObserver:
    def __init__(
        self,
        *observers: AgentExecutionObserver,
    ):
        self.observers = tuple(observers)

    def record(
        self,
        event: AgentExecutionEvent,
    ) -> None:
        for observer in self.observers:
            try:
                observer.record(event)
            except Exception:  # noqa: BLE001
                logger.warning("Agent execution audit observer failed.")


class CompositeToolExecutionObserver:
    def __init__(
        self,
        *observers: ToolExecutionObserver,
    ):
        self.observers = tuple(observers)

    def record(
        self,
        event: ToolExecutionEvent,
    ) -> None:
        for observer in self.observers:
            try:
                observer.record(event)
            except Exception:  # noqa: BLE001
                logger.warning("Tool execution audit observer failed.")
