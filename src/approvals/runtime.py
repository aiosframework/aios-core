from src.approvals.postgres_repository import (
    PostgresApprovalRepository,
)
from src.core.settings import settings

approval_repository = PostgresApprovalRepository(
    host=settings.POSTGRES_HOST,
    port=settings.POSTGRES_PORT,
    dbname=settings.POSTGRES_DB,
    user=settings.POSTGRES_USER,
    password=settings.POSTGRES_PASSWORD,
    ttl_seconds=(settings.APPROVAL_TTL_SECONDS),
)
