import pytest
from fastapi.testclient import (
    TestClient,
)

from src.api import main as api_main
from src.connectors.operations import (
    ConnectorReadiness,
)
from src.core.engine import (
    DependencyReadiness,
    engine,
)
from src.llm.gateway import llm_gateway


def test_dependency_readiness_is_ready_when_every_dependency_is_ready(
    monkeypatch,
):
    monkeypatch.setattr(
        engine,
        "_postgres_ready",
        lambda: True,
    )
    monkeypatch.setattr(
        engine,
        "_redis_ready",
        lambda: True,
    )
    monkeypatch.setattr(
        engine,
        "_qdrant_ready",
        lambda: True,
    )
    monkeypatch.setattr(
        llm_gateway,
        "is_ready",
        lambda: True,
    )

    state = engine.dependency_readiness()

    assert state == DependencyReadiness(
        postgres=True,
        redis=True,
        qdrant=True,
        litellm=True,
    )

    assert state.ready is True


@pytest.mark.parametrize(
    "failed_dependency",
    (
        "postgres",
        "redis",
        "qdrant",
        "litellm",
    ),
)
def test_dependency_readiness_requires_every_dependency(
    monkeypatch,
    failed_dependency,
):
    monkeypatch.setattr(
        engine,
        "_postgres_ready",
        lambda: failed_dependency != "postgres",
    )
    monkeypatch.setattr(
        engine,
        "_redis_ready",
        lambda: failed_dependency != "redis",
    )
    monkeypatch.setattr(
        engine,
        "_qdrant_ready",
        lambda: failed_dependency != "qdrant",
    )
    monkeypatch.setattr(
        llm_gateway,
        "is_ready",
        lambda: failed_dependency != "litellm",
    )

    state = engine.dependency_readiness()

    assert state.ready is False


def test_public_ready_requires_dependencies_and_connectors(
    monkeypatch,
):
    monkeypatch.setattr(
        api_main.engine,
        "dependency_readiness",
        lambda: DependencyReadiness(
            postgres=True,
            redis=True,
            qdrant=True,
            litellm=True,
        ),
    )

    monkeypatch.setattr(
        api_main,
        "connector_readiness",
        lambda *args: ConnectorReadiness(
            ready=True,
            registered=2,
            started=2,
        ),
    )

    with TestClient(api_main.app) as client:
        response = client.get("/ready")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ready",
        "connectors_registered": 2,
        "connectors_started": 2,
    }


def test_public_ready_failure_is_generic_and_safe(
    monkeypatch,
):
    monkeypatch.setattr(
        api_main.engine,
        "dependency_readiness",
        lambda: DependencyReadiness(
            postgres=False,
            redis=True,
            qdrant=True,
            litellm=True,
        ),
    )

    monkeypatch.setattr(
        api_main,
        "connector_readiness",
        lambda *args: ConnectorReadiness(
            ready=True,
            registered=0,
            started=0,
        ),
    )

    with TestClient(api_main.app) as client:
        response = client.get("/ready")

    assert response.status_code == 503

    assert response.json() == {"detail": ("Service is not ready.")}

    body = response.text.lower()

    for forbidden in (
        "postgres",
        "redis",
        "qdrant",
        "litellm",
        "localhost",
        "password",
        "credential",
        "authorization",
        "bearer",
        "token",
        "http://",
        "https://",
    ):
        assert forbidden not in body
