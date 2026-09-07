import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.api.dependencies import authenticated_principal
from src.core.settings import settings
from src.ingestion.authorized_service import AuthorizedDocumentIngestionService
from src.ingestion.base import IngestionStoreError, IngestionValidationError
from src.security.base import Principal

OPERATOR = Principal(
    subject="operator-1",
    roles=frozenset({"operator"}),
)

VIEWER = Principal(
    subject="viewer-1",
    roles=frozenset({"viewer"}),
)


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
        return ("chunk-1", "chunk-2")


class FailingAuthorizedService:
    def __init__(self, error):
        self.error = error
        self.calls = []

    def ingest_document(
        self,
        *,
        principal,
        source_key,
        text,
    ):
        self.calls.append(
            {
                "principal": principal,
                "source_key": source_key,
                "text": text,
            }
        )
        raise self.error


@pytest.fixture(autouse=True)
def clear_dependency_overrides():
    api_main.app.dependency_overrides.clear()
    yield
    api_main.app.dependency_overrides.clear()


def client_for(principal):
    api_main.app.dependency_overrides[authenticated_principal] = lambda: principal
    return TestClient(api_main.app)


def test_ingestion_api_binds_owner_to_authenticated_principal(
    monkeypatch,
):
    delegate = FakeDocumentIngestionService()

    monkeypatch.setattr(
        api_main,
        "authorized_document_ingestion_service",
        AuthorizedDocumentIngestionService(
            service=delegate,
        ),
    )

    response = client_for(OPERATOR).post(
        "/documents/ingest",
        json={
            "source_key": "doc-1",
            "text": "synthetic document",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_ids": [
            "chunk-1",
            "chunk-2",
        ]
    }
    assert delegate.calls == [
        {
            "owner_subject": "operator-1",
            "source_key": "doc-1",
            "text": "synthetic document",
        }
    ]


def test_ingestion_api_rejects_client_owner_subject(
    monkeypatch,
):
    delegate = FakeDocumentIngestionService()

    monkeypatch.setattr(
        api_main,
        "authorized_document_ingestion_service",
        AuthorizedDocumentIngestionService(
            service=delegate,
        ),
    )

    response = client_for(OPERATOR).post(
        "/documents/ingest",
        json={
            "source_key": "doc-1",
            "text": "synthetic document",
            "owner_subject": "foreign-owner",
        },
    )

    assert response.status_code == 422
    assert delegate.calls == []


def test_ingestion_api_rejects_unauthorized_principal(
    monkeypatch,
):
    delegate = FakeDocumentIngestionService()

    monkeypatch.setattr(
        api_main,
        "authorized_document_ingestion_service",
        AuthorizedDocumentIngestionService(
            service=delegate,
        ),
    )

    response = client_for(VIEWER).post(
        "/documents/ingest",
        json={
            "source_key": "doc-1",
            "text": "synthetic document",
        },
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "Operation is not authorized."}
    assert delegate.calls == []


def test_ingestion_api_requires_authentication(
    monkeypatch,
):
    delegate = FakeDocumentIngestionService()

    monkeypatch.setattr(
        api_main,
        "authorized_document_ingestion_service",
        AuthorizedDocumentIngestionService(
            service=delegate,
        ),
    )

    def unauthenticated():
        raise HTTPException(
            status_code=401,
            detail="Authentication failed.",
        )

    api_main.app.dependency_overrides[authenticated_principal] = unauthenticated

    response = TestClient(api_main.app).post(
        "/documents/ingest",
        json={
            "source_key": "doc-1",
            "text": "synthetic document",
        },
    )

    assert response.status_code == 401
    assert delegate.calls == []


def test_ingestion_validation_error_maps_to_400(
    monkeypatch,
):
    service = FailingAuthorizedService(IngestionValidationError("Ingestion document is invalid."))

    monkeypatch.setattr(
        api_main,
        "authorized_document_ingestion_service",
        service,
    )

    response = client_for(OPERATOR).post(
        "/documents/ingest",
        json={
            "source_key": "doc-1",
            "text": "synthetic document",
        },
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Ingestion document is invalid."}


def test_ingestion_backend_error_maps_to_generic_503(
    monkeypatch,
):
    service = FailingAuthorizedService(IngestionStoreError("sensitive synthetic backend detail"))

    monkeypatch.setattr(
        api_main,
        "authorized_document_ingestion_service",
        service,
    )

    response = client_for(OPERATOR).post(
        "/documents/ingest",
        json={
            "source_key": "doc-1",
            "text": "synthetic document",
        },
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Document ingestion is unavailable."}
    assert "sensitive synthetic backend detail" not in response.text


def test_ingestion_api_rejects_client_approval_id(
    monkeypatch,
):
    delegate = FakeDocumentIngestionService()

    monkeypatch.setattr(
        api_main,
        "authorized_document_ingestion_service",
        AuthorizedDocumentIngestionService(
            service=delegate,
        ),
    )

    response = client_for(OPERATOR).post(
        "/documents/ingest",
        json={
            "source_key": "doc-1",
            "text": "synthetic document",
            "approval_id": "client-controlled",
        },
    )

    assert response.status_code == 422
    assert delegate.calls == []


def test_ingestion_api_enforces_server_source_key_limit(
    monkeypatch,
):
    delegate = FakeDocumentIngestionService()

    monkeypatch.setattr(
        api_main,
        "authorized_document_ingestion_service",
        AuthorizedDocumentIngestionService(
            service=delegate,
        ),
    )

    response = client_for(OPERATOR).post(
        "/documents/ingest",
        json={
            "source_key": "x" * (settings.RAG_MAX_SOURCE_KEY_CHARS + 1),
            "text": "synthetic document",
        },
    )

    assert response.status_code == 422
    assert delegate.calls == []


def test_ingestion_api_enforces_server_document_limit(
    monkeypatch,
):
    delegate = FakeDocumentIngestionService()

    monkeypatch.setattr(
        api_main,
        "authorized_document_ingestion_service",
        AuthorizedDocumentIngestionService(
            service=delegate,
        ),
    )

    response = client_for(OPERATOR).post(
        "/documents/ingest",
        json={
            "source_key": "doc-1",
            "text": "x" * (settings.RAG_MAX_DOCUMENT_CHARS + 1),
        },
    )

    assert response.status_code == 422
    assert delegate.calls == []
