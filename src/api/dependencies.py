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
    CHAT_EXECUTE = "chat.execute"
    AGENT_EXECUTE = "agent.execute"
    SESSION_READ = "session.read"
    SESSION_DELETE = "session.delete"


API_ROLE_CAPABILITIES: dict[
    str,
    frozenset[APICapability],
] = {
    "operator": frozenset(
        {
            APICapability.INVENTORY_READ,
            APICapability.CHAT_EXECUTE,
            APICapability.AGENT_EXECUTE,
            APICapability.SESSION_READ,
            APICapability.SESSION_DELETE,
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


def require_api_capability(
    capability: APICapability,
):
    def required_principal(
        principal: Annotated[
            Principal,
            Depends(authenticated_principal),
        ],
    ) -> Principal:
        if not principal_has_api_capability(
            principal,
            capability,
        ):
            raise HTTPException(
                status_code=403,
                detail=("Operation is not authorized."),
            )

        return principal

    return required_principal


inventory_principal = require_api_capability(APICapability.INVENTORY_READ)

chat_principal = require_api_capability(APICapability.CHAT_EXECUTE)

agent_principal = require_api_capability(APICapability.AGENT_EXECUTE)

session_read_principal = require_api_capability(APICapability.SESSION_READ)

session_delete_principal = require_api_capability(APICapability.SESSION_DELETE)
