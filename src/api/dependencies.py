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

from src.security.authorization import (
    Capability,
    principal_has_capability,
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


def require_api_capability(
    capability: Capability,
):
    def required_principal(
        principal: Annotated[
            Principal,
            Depends(authenticated_principal),
        ],
    ) -> Principal:
        if not principal_has_capability(
            principal,
            capability,
        ):
            raise HTTPException(
                status_code=403,
                detail=("Operation is not authorized."),
            )

        return principal

    return required_principal


inventory_principal = require_api_capability(Capability.INVENTORY_READ)

document_ingest_principal = require_api_capability(Capability.DOCUMENT_INGEST)

chat_principal = require_api_capability(Capability.CHAT_EXECUTE)

agent_principal = require_api_capability(Capability.AGENT_EXECUTE)

session_read_principal = require_api_capability(Capability.SESSION_READ)

session_delete_principal = require_api_capability(Capability.SESSION_DELETE)

approval_principal = require_api_capability(Capability.APPROVAL_DECIDE)


approval_read_principal = require_api_capability(Capability.APPROVAL_READ)


approval_maintenance_principal = require_api_capability(Capability.APPROVAL_MAINTAIN)


def execution_maintenance_principal(
    principal: Annotated[
        Principal,
        Depends(authenticated_principal),
    ],
) -> Principal:
    if not principal_has_capability(
        principal,
        Capability.EXECUTION_MAINTAIN,
    ):
        raise HTTPException(
            status_code=403,
            detail=("Operation is not authorized."),
        )

    return principal
