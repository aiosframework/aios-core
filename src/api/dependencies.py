from enum import Enum
from typing import Annotated

from fastapi import (
    Depends,
    HTTPException,
    Security,
)
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)

from src.security.base import (
    AuthenticationError,
    Principal,
    PrincipalConfigurationError,
)
from src.security.runtime import (
    build_authenticator,
)
from src.security.static_token import (
    AuthenticationConfigurationError,
)

_bearer = HTTPBearer(auto_error=False)


def authenticated_principal(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Security(_bearer),
    ],
) -> Principal:
    credential = None if credentials is None else credentials.credentials

    try:
        authenticator = build_authenticator()
    except (
        AuthenticationConfigurationError,
        PrincipalConfigurationError,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail="Authentication unavailable.",
        ) from exc

    try:
        return authenticator.authenticate(credential)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=401,
            detail="Authentication failed.",
            headers={
                "WWW-Authenticate": "Bearer",
            },
        ) from exc


class APICapability(str, Enum):
    INVENTORY_READ = "inventory.read"


API_ROLE_CAPABILITIES = {
    "operator": frozenset(
        {
            APICapability.INVENTORY_READ,
        }
    ),
}


def principal_has_api_capability(
    principal: Principal,
    capability: APICapability,
) -> bool:
    for role in principal.roles:
        capabilities = API_ROLE_CAPABILITIES.get(
            role.strip().lower(),
            frozenset(),
        )

        if capability in capabilities:
            return True

    return False


def inventory_principal(
    principal: Annotated[
        Principal,
        Depends(authenticated_principal),
    ],
) -> Principal:
    if not principal_has_api_capability(
        principal,
        APICapability.INVENTORY_READ,
    ):
        raise HTTPException(
            status_code=403,
            detail="Operation is not authorized.",
        )

    return principal
