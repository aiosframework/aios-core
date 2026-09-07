from src.ingestion.service import DocumentIngestionService
from src.security.authorization import Capability, principal_has_capability
from src.security.base import Principal


class DocumentIngestionAuthorizationError(PermissionError):
    pass


class AuthorizedDocumentIngestionService:
    def __init__(
        self,
        *,
        service: DocumentIngestionService,
    ):
        self._service = service

    def ingest_document(
        self,
        *,
        principal: Principal,
        source_key: str,
        text: str,
    ) -> tuple[str, ...]:
        if not principal_has_capability(
            principal,
            Capability.DOCUMENT_INGEST,
        ):
            raise DocumentIngestionAuthorizationError("Document ingestion is not authorized.")

        return self._service.ingest_document(
            owner_subject=principal.subject,
            source_key=source_key,
            text=text,
        )
