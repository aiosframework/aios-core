from src.agents.observability import (
    LoggingAgentExecutionObserver,
)
from src.core.engine import (
    _build_agent_service,
)
from src.observability.execution_audit import (
    CompositeAgentExecutionObserver,
    CompositeToolExecutionObserver,
    PostgresAgentExecutionObserver,
    PostgresExecutionAuditRepository,
    PostgresToolExecutionObserver,
)
from src.observability.runtime import (
    execution_audit_repository,
)
from src.tools.observability import (
    LoggingToolExecutionObserver,
)
from src.tools.runtime import (
    build_tool_runtime,
)


def synthetic_repository():
    return PostgresExecutionAuditRepository(
        host="localhost",
        port=5432,
        dbname="synthetic-db",
        user="synthetic-user",
        password=("synthetic-password"),
    )


def test_tool_runtime_without_audit_repository_preserves_logging_only():
    runtime = build_tool_runtime(
        filesystem_enabled=False,
        filesystem_root=None,
        filesystem_max_read_bytes=65536,
        https_enabled=False,
        approval_repository_instance=None,
        execution_audit_repository_instance=None,
    )

    assert isinstance(
        runtime.tool_execution_observer,
        LoggingToolExecutionObserver,
    )


def test_tool_runtime_with_audit_repository_uses_fail_safe_composite():
    runtime = build_tool_runtime(
        filesystem_enabled=False,
        filesystem_root=None,
        filesystem_max_read_bytes=65536,
        https_enabled=False,
        approval_repository_instance=None,
        execution_audit_repository_instance=(synthetic_repository()),
    )

    observer = runtime.tool_execution_observer

    assert isinstance(
        observer,
        CompositeToolExecutionObserver,
    )

    assert len(observer.observers) == 2

    assert isinstance(
        observer.observers[0],
        LoggingToolExecutionObserver,
    )

    assert isinstance(
        observer.observers[1],
        PostgresToolExecutionObserver,
    )


def test_agent_service_uses_logging_and_postgres_composite():
    service = _build_agent_service()

    observer = service.observer

    assert isinstance(
        observer,
        CompositeAgentExecutionObserver,
    )

    assert len(observer.observers) == 2

    assert isinstance(
        observer.observers[0],
        LoggingAgentExecutionObserver,
    )

    assert isinstance(
        observer.observers[1],
        PostgresAgentExecutionObserver,
    )


def test_execution_audit_runtime_reuses_central_postgres_settings():
    assert isinstance(
        execution_audit_repository,
        PostgresExecutionAuditRepository,
    )
