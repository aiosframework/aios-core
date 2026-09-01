from src.core.settings import settings
from src.sessions.postgres_repository import (
    PostgresSessionRepository,
)

session_repository = PostgresSessionRepository(
    host=settings.POSTGRES_HOST,
    port=settings.POSTGRES_PORT,
    dbname=settings.POSTGRES_DB,
    user=settings.POSTGRES_USER,
    password=settings.POSTGRES_PASSWORD,
)


from src.sessions.postgres_conversation_repository import (
    PostgresConversationRepository,
)

conversation_repository = PostgresConversationRepository(
    host=settings.POSTGRES_HOST,
    port=settings.POSTGRES_PORT,
    dbname=settings.POSTGRES_DB,
    user=settings.POSTGRES_USER,
    password=settings.POSTGRES_PASSWORD,
)
