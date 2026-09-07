from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "AIOS"
    APP_VERSION: str = "0.1.0"
    DEPLOYMENT_MODE: str = "development"

    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "aios"
    POSTGRES_USER: str = "aios"
    POSTGRES_PASSWORD: str = "change_this_password"

    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379

    MEMORY_TTL_SECONDS: int = 3600
    MEMORY_MAX_MESSAGES: int = 20

    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    RAG_COLLECTION_NAME: str = "aios-rag"
    RAG_MAX_RESULTS: int = 8
    RAG_MAX_CHUNK_CHARS: int = 12000
    RAG_MAX_SOURCE_KEY_CHARS: int = 512
    RAG_CHUNK_SIZE_CHARS: int = 4000
    RAG_CHUNK_OVERLAP_CHARS: int = 400
    RAG_MAX_DOCUMENT_CHARS: int = 1_000_000
    RAG_CONTEXT_MAX_CHARS: int = 12000

    API_AUTH_TOKEN: SecretStr | None = None
    API_AUTH_SUBJECT: str = "local-operator"
    API_AUTH_ROLES: str = ""

    APPROVAL_TTL_SECONDS: int = 900
    APPROVAL_RETENTION_SECONDS: int = 2592000
    EXECUTION_AUDIT_RETENTION_DAYS: int = 30

    FILESYSTEM_CONNECTOR_ENABLED: bool = False
    FILESYSTEM_CONNECTOR_ROOT: str | None = None
    FILESYSTEM_MAX_READ_BYTES: int = 65536

    HTTPS_CONNECTOR_ENABLED: bool = False
    HTTPS_CONNECTOR_NAME: str = "external-api"
    HTTPS_CONNECTOR_DESCRIPTION: str = "Configured external HTTPS API."
    HTTPS_CONNECTOR_BASE_URL: str | None = None
    HTTPS_CONNECTOR_ALLOWED_HOSTS: str = ""
    HTTPS_CONNECTOR_TIMEOUT_SECONDS: float = 5.0
    HTTPS_CONNECTOR_MAX_RESPONSE_BYTES: int = 1048576
    HTTPS_CONNECTOR_BEARER_TOKEN: SecretStr | None = None

    LITELLM_URL: str = "http://localhost:4000"
    LITELLM_MASTER_KEY: str
    LITELLM_MODEL: str = "aios-free"
    LITELLM_EMBEDDING_MODEL: str = "aios-embedding"
    EMBEDDING_MAX_INPUT_CHARS: int = 12000
    EMBEDDING_DIMENSIONS: int = 1536
    EMBEDDING_MAX_DIMENSIONS: int = 8192

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
