from fastapi.testclient import TestClient

from src.api.dependencies import (
    authenticated_principal,
)
from src.api.main import app
from src.security.base import Principal

INVENTORY_PATHS = (
    "/agents",
    "/tools",
    "/routing/profiles",
)


def test_inventory_routes_deny_authenticated_viewer():
    viewer = Principal(
        subject="inventory-viewer",
        roles=frozenset({"viewer"}),
    )

    previous = app.dependency_overrides.get(authenticated_principal)

    app.dependency_overrides[authenticated_principal] = lambda: viewer

    try:
        with TestClient(app) as client:
            responses = [client.get(path) for path in INVENTORY_PATHS]
    finally:
        if previous is None:
            app.dependency_overrides.pop(
                authenticated_principal,
                None,
            )
        else:
            app.dependency_overrides[authenticated_principal] = previous

    for response in responses:
        assert response.status_code == 403
        assert response.json() == {"detail": ("Operation is not authorized.")}
