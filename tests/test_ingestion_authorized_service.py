import inspect

import pytest

from src.ingestion.authorized_service import (
    AuthorizedDocumentIngestionService,
    DocumentIngestionAuthorizationError,
)
from src.security.authorization import (
    Capability,
    principal_has_capability,
)
from src.security.base import Principal


class FakeDocumentIngestionService:
    def __init__(self):
        self.calls = []

    def ingest_document(
        self,
        *,
        owner_subject,
        source_key,
        text,
    ):
        self.calls.append(
            {
                "owner_subject": owner_subject,
                "source_key": source_key,
                "text": text,
            }
        )
        return ("doc-id",)


def test_document_ingest_capability_is_registered():
    assert Capability.DOCUMENT_INGEST.value == "document.ingest"

    operator = Principal(
        subject="operator-1",
        roles=frozenset({"operator"}),
    )
    viewer = Principal(
        subject="viewer-1",
        roles=frozenset({"viewer"}),
    )

    assert principal_has_capability(
        operator,
        Capability.DOCUMENT_INGEST,
    )
    assert not principal_has_capability(
        viewer,
        Capability.DOCUMENT_INGEST,
    )


def test_authorized_ingestion_binds_owner_to_principal_subject():
    delegate = FakeDocumentIngestionService()
    service = AuthorizedDocumentIngestionService(
        service=delegate,
    )
    principal = Principal(
        subject="operator-1",
        roles=frozenset({"operator"}),
    )

    result = service.ingest_document(
        principal=principal,
        source_key="doc-1",
        text="synthetic document",
    )

    assert result == ("doc-id",)
    assert delegate.calls == [
        {
            "owner_subject": "operator-1",
            "source_key": "doc-1",
            "text": "synthetic document",
        }
    ]


def test_unauthorized_ingestion_does_not_call_delegate():
    delegate = FakeDocumentIngestionService()
    service = AuthorizedDocumentIngestionService(
        service=delegate,
    )
    principal = Principal(
        subject="viewer-1",
        roles=frozenset({"viewer"}),
    )

    with pytest.raises(
        DocumentIngestionAuthorizationError,
        match="^Document ingestion is not authorized\\.$",
    ):
        service.ingest_document(
            principal=principal,
            source_key="doc-1",
            text="synthetic document",
        )

    assert delegate.calls == []


def test_authorized_boundary_does_not_accept_owner_subject():
    parameters = inspect.signature(AuthorizedDocumentIngestionService.ingest_document).parameters

    assert "principal" in parameters
    assert "source_key" in parameters
    assert "text" in parameters
    assert "owner_subject" not in parameters
