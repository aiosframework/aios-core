from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

import src.observability.execution_audit as audit_module
from src.agents.observability import (
    AgentExecutionEvent,
)
from src.observability.execution_audit import (
    CompositeAgentExecutionObserver,
    CompositeToolExecutionObserver,
    ExecutionAuditRepositoryError,
    ExecutionAuditValidationError,
    PostgresAgentExecutionObserver,
    PostgresExecutionAuditRepository,
    PostgresToolExecutionObserver,
)
from src.tools.observability import (
    ToolExecutionEvent,
)


class FakeCursor:
    def __init__(
        self,
        *,
        rowcount=0,
    ):
        self.executions = []
        self.rowcount = rowcount

    def __enter__(
        self,
    ):
        return self

    def __exit__(
        self,
        exc_type,
        exc,
        traceback,
    ):
        return False

    def execute(
        self,
        query,
        params,
    ):
        self.executions.append(
            (
                query,
                params,
            )
        )


class FakeConnection:
    def __init__(
        self,
        cursor,
    ):
        self.fake_cursor = cursor

    def __enter__(
        self,
    ):
        return self

    def __exit__(
        self,
        exc_type,
        exc,
        traceback,
    ):
        return False

    def cursor(
        self,
    ):
        return self.fake_cursor


def repository():
    return PostgresExecutionAuditRepository(
        host="localhost",
        port=5432,
        dbname="synthetic-db",
        user="synthetic-user",
        password=("synthetic-password"),
    )


def agent_event():
    return AgentExecutionEvent(
        execution_id=str(uuid4()),
        agent_name="safe-agent",
        duration_ms=1.5,
        outcome="succeeded",
        error_type=None,
        session_present=False,
    )


def tool_event():
    return ToolExecutionEvent(
        tool_name="safe-tool",
        duration_ms=2.5,
        success=False,
        error_type=("ToolExecutionError"),
        session_present=True,
        policy_decision=("approval_required"),
        policy_source=("security_contract"),
        execution_id=str(uuid4()),
    )


def test_execution_audit_migration_stores_safe_metadata_only():
    source = Path("migrations/0007_create_execution_audit.sql").read_text().lower()

    assert "aios_execution_events" in source

    assert "execution_id uuid not null" in " ".join(source.split())

    assert "component" in source

    assert "duration_ms" in source

    assert "policy_decision" in source

    assert "policy_source" in source

    assert "idx_aios_execution_events_execution_id" in source

    for forbidden in (
        "prompt",
        "response_body",
        "arguments",
        "principal",
        "approval_id",
        "session_id",
        "authorization",
        "credential",
        "bearer",
        "secret",
        "token",
    ):
        assert forbidden not in source


def test_repository_records_agent_safe_metadata(
    monkeypatch,
):
    cursor = FakeCursor()

    connection = FakeConnection(cursor)

    monkeypatch.setattr(
        audit_module.psycopg,
        "connect",
        lambda **kwargs: connection,
    )

    event = agent_event()

    repository().record_agent(event)

    assert len(cursor.executions) == 1

    query, params = cursor.executions[0]

    assert "INSERT INTO" in query

    assert "aios_execution_events" in query

    assert params == (
        event.execution_id,
        "agent",
        "safe-agent",
        "succeeded",
        1.5,
        None,
        False,
        None,
        None,
    )


def test_repository_records_tool_policy_metadata(
    monkeypatch,
):
    cursor = FakeCursor()

    monkeypatch.setattr(
        audit_module.psycopg,
        "connect",
        lambda **kwargs: FakeConnection(cursor),
    )

    event = tool_event()

    repository().record_tool(event)

    _, params = cursor.executions[0]

    assert params == (
        event.execution_id,
        "tool",
        "safe-tool",
        "failed",
        2.5,
        "ToolExecutionError",
        True,
        "approval_required",
        "security_contract",
    )


def test_repository_database_error_is_generic(
    monkeypatch,
):
    secret = "synthetic-database-secret"

    def fail_connect(
        **kwargs,
    ):
        raise psycopg.OperationalError(secret)

    monkeypatch.setattr(
        audit_module.psycopg,
        "connect",
        fail_connect,
    )

    with pytest.raises(ExecutionAuditRepositoryError) as captured:
        repository().record_agent(agent_event())

    assert secret not in str(captured.value)


def test_repository_cleanup_is_bounded(
    monkeypatch,
):
    cursor = FakeCursor(rowcount=7)

    monkeypatch.setattr(
        audit_module.psycopg,
        "connect",
        lambda **kwargs: FakeConnection(cursor),
    )

    deleted = repository().cleanup(retention_days=30)

    assert deleted == 7

    query, params = cursor.executions[0]

    assert "DELETE FROM" in query

    assert "aios_execution_events" in query

    assert params == (30,)


@pytest.mark.parametrize(
    "value",
    [
        True,
        0,
        -1,
        3651,
        "30",
    ],
)
def test_repository_cleanup_rejects_invalid_retention(
    value,
):
    with pytest.raises(ExecutionAuditValidationError):
        repository().cleanup(retention_days=value)


def test_composite_agent_observer_is_fail_safe(
    caplog,
):
    secret = "synthetic-agent-sink-secret"

    recorded = []

    class FailingObserver:
        @staticmethod
        def record(
            event,
        ):
            raise RuntimeError(secret)

    class HealthyObserver:
        @staticmethod
        def record(
            event,
        ):
            recorded.append(event)

    event = agent_event()

    CompositeAgentExecutionObserver(
        FailingObserver(),
        HealthyObserver(),
    ).record(event)

    assert recorded == [event]

    assert secret not in (caplog.text)

    assert "Agent execution audit observer failed." in caplog.text


def test_composite_tool_observer_is_fail_safe(
    caplog,
):
    secret = "synthetic-tool-sink-secret"

    recorded = []

    class FailingObserver:
        @staticmethod
        def record(
            event,
        ):
            raise RuntimeError(secret)

    class HealthyObserver:
        @staticmethod
        def record(
            event,
        ):
            recorded.append(event)

    event = tool_event()

    CompositeToolExecutionObserver(
        FailingObserver(),
        HealthyObserver(),
    ).record(event)

    assert recorded == [event]

    assert secret not in (caplog.text)

    assert "Tool execution audit observer failed." in caplog.text


def test_postgres_agent_observer_delegates():
    recorded = []

    class RecordingRepository:
        @staticmethod
        def record_agent(
            event,
        ):
            recorded.append(event)

    event = agent_event()

    PostgresAgentExecutionObserver(RecordingRepository()).record(event)

    assert recorded == [event]


def test_postgres_tool_observer_delegates():
    recorded = []

    class RecordingRepository:
        @staticmethod
        def record_tool(
            event,
        ):
            recorded.append(event)

    event = tool_event()

    PostgresToolExecutionObserver(RecordingRepository()).record(event)

    assert recorded == [event]


class QueryCursor(FakeCursor):
    def __init__(
        self,
        *,
        rows,
    ):
        super().__init__()
        self.rows = rows

    def fetchall(
        self,
    ):
        return self.rows


class QueryConnection(FakeConnection):
    def cursor(
        self,
        *args,
        **kwargs,
    ):
        return self.fake_cursor


def audit_row(
    *,
    execution_id=None,
):
    from datetime import (
        UTC,
        datetime,
    )
    from uuid import uuid4

    return {
        "execution_id": (execution_id or str(uuid4())),
        "component": "tool",
        "component_name": ("calculator"),
        "outcome": "succeeded",
        "duration_ms": 1.25,
        "error_type": None,
        "policy_decision": "allow",
        "policy_source": "tool",
        "created_at": (datetime.now(UTC)),
    }


def test_execution_audit_list_recent_returns_safe_metadata(
    monkeypatch,
):
    cursor = QueryCursor(rows=[audit_row()])

    monkeypatch.setattr(
        audit_module.psycopg,
        "connect",
        lambda **kwargs: QueryConnection(cursor),
    )

    records = repository().list_recent(limit=25)

    assert len(records) == 1

    record = records[0]

    assert set(vars(record)) == {
        "execution_id",
        "component",
        "component_name",
        "outcome",
        "duration_ms",
        "error_type",
        "policy_decision",
        "policy_source",
        "created_at",
    }

    query, params = cursor.executions[0]

    assert "session_present" not in query

    assert params == (25,)


def test_execution_audit_list_recent_filters_by_valid_uuid(
    monkeypatch,
):
    from uuid import uuid4

    execution_id = str(uuid4())

    cursor = QueryCursor(rows=[audit_row(execution_id=(execution_id))])

    monkeypatch.setattr(
        audit_module.psycopg,
        "connect",
        lambda **kwargs: QueryConnection(cursor),
    )

    records = repository().list_recent(execution_id=(execution_id))

    assert records[0].execution_id == execution_id

    query, params = cursor.executions[0]

    assert "WHERE" in query

    assert "execution_id = %s" in query

    assert params == (
        execution_id,
        50,
    )


@pytest.mark.parametrize(
    "execution_id",
    [
        "",
        "not-a-uuid",
        "00000000",
    ],
)
def test_execution_audit_list_recent_rejects_invalid_execution_id(
    execution_id,
):
    with pytest.raises(ExecutionAuditValidationError):
        repository().list_recent(execution_id=(execution_id))


@pytest.mark.parametrize(
    "limit",
    [
        True,
        0,
        201,
        "50",
    ],
)
def test_execution_audit_list_recent_rejects_invalid_limit(
    limit,
):
    with pytest.raises(ExecutionAuditValidationError):
        repository().list_recent(limit=limit)


def test_execution_audit_record_rejects_non_uuid_execution_id():
    event = agent_event()

    invalid = type(event)(
        execution_id="not-a-uuid",
        agent_name=(event.agent_name),
        duration_ms=(event.duration_ms),
        outcome=event.outcome,
        error_type=(event.error_type),
        session_present=(event.session_present),
    )

    with pytest.raises(ExecutionAuditValidationError):
        repository().record_agent(invalid)
