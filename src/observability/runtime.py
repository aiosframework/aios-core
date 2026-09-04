from src.core.settings import settings
from src.observability.execution_audit import (
    PostgresExecutionAuditRepository,
)

execution_audit_repository = PostgresExecutionAuditRepository(
    host=settings.POSTGRES_HOST,
    port=settings.POSTGRES_PORT,
    dbname=settings.POSTGRES_DB,
    user=settings.POSTGRES_USER,
    password=settings.POSTGRES_PASSWORD,
)
