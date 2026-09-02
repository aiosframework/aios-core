from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from src.agents.runtime import agent_registry
from src.api.dependencies import (
    authenticated_principal,
    inventory_principal,
)
from src.core.engine import (
    AIEngineApprovalRequiredError,
    AIEngineAuthorizationError,
    AIEngineDependencyError,
    AIEngineError,
    AIEngineInputError,
    engine,
)
from src.core.models import (
    AgentRunRequest,
    AgentRunResponse,
    AgentsResponse,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    RoutingProfilesResponse,
    SessionClearResponse,
    SessionMessagesResponse,
    ToolsResponse,
)
from src.core.settings import settings
from src.llm.router import model_router
from src.security.base import Principal
from src.tools.runtime import tool_registry

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Artificial Intelligence Operating System",
)


@app.exception_handler(AIEngineDependencyError)
async def dependency_error_handler(_, exc: AIEngineDependencyError):
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)},
    )


@app.get("/")
def root():
    return {
        "project": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
    }


@app.get("/health", response_model=HealthResponse)
def health():
    return engine.health()


@app.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(authenticated_principal)],
)
def chat(
    request: ChatRequest,
    principal: Annotated[
        Principal,
        Depends(authenticated_principal),
    ],
):
    try:
        return engine.chat(
            request.message,
            profile=request.profile,
            session_id=request.session_id,
            principal=principal,
        )
    except AIEngineInputError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except AIEngineAuthorizationError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc
    except AIEngineError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc


@app.get(
    "/agents",
    response_model=AgentsResponse,
    dependencies=[Depends(inventory_principal)],
)
def agents():
    return {"agents": agent_registry.names()}


@app.get(
    "/tools",
    response_model=ToolsResponse,
    dependencies=[Depends(inventory_principal)],
)
def tools():
    return {
        "tools": [
            {
                "name": name,
                "description": (tool_registry.get(name).description),
            }
            for name in tool_registry.names()
        ]
    }


@app.post(
    "/agents/{agent_name}/run",
    response_model=AgentRunResponse,
)
def run_agent(
    agent_name: str,
    request: AgentRunRequest,
    principal: Annotated[
        Principal,
        Depends(authenticated_principal),
    ],
):
    try:
        return engine.run_agent(
            agent_name,
            request.message,
            session_id=request.session_id,
            context=request.context,
            principal=principal,
        )
    except AIEngineInputError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except AIEngineApprovalRequiredError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc
    except AIEngineAuthorizationError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc
    except AIEngineError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc


@app.get(
    "/routing/profiles",
    response_model=RoutingProfilesResponse,
    dependencies=[Depends(inventory_principal)],
)
def routing_profiles():
    return {
        "profiles": model_router.profile_details(),
    }


@app.get(
    "/sessions/{session_id}/messages",
    response_model=SessionMessagesResponse,
    dependencies=[Depends(authenticated_principal)],
)
def session_messages(
    session_id: str,
    principal: Annotated[
        Principal,
        Depends(authenticated_principal),
    ],
):
    try:
        return {
            "session_id": session_id,
            "messages": (
                engine.get_session_messages(
                    session_id,
                    principal=principal,
                )
            ),
        }
    except AIEngineInputError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except AIEngineAuthorizationError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc


@app.delete(
    "/sessions/{session_id}",
    response_model=SessionClearResponse,
    dependencies=[Depends(authenticated_principal)],
)
def clear_session(
    session_id: str,
    principal: Annotated[
        Principal,
        Depends(authenticated_principal),
    ],
):
    try:
        engine.clear_session(
            session_id,
            principal=principal,
        )

        return {
            "session_id": session_id,
            "status": "cleared",
        }
    except AIEngineInputError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except AIEngineAuthorizationError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc
