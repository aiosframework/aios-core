import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from src.agents.runtime import agent_registry
from src.api.dependencies import (
    agent_principal,
    approval_maintenance_principal,
    approval_principal,
    approval_read_principal,
    chat_principal,
    document_ingest_principal,
    execution_maintenance_principal,
    inventory_principal,
    session_delete_principal,
    session_read_principal,
)
from src.approvals.base import (
    ApprovalDecisionError,
    ApprovalRepositoryError,
    ApprovalValidationError,
)
from src.approvals.runtime import approval_repository
from src.connectors.lifecycle import ConnectorLifecycleError
from src.connectors.operations import (
    ConnectorOperationsError,
    build_connector_inventory,
    connector_readiness,
)
from src.core.deployment import (
    DeploymentConfigurationError,
    validate_deployment_configuration,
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
    ApprovalCleanupResponse,
    ApprovalsResponse,
    ChatRequest,
    ChatResponse,
    ConnectorsResponse,
    DocumentIngestRequest,
    DocumentIngestResponse,
    ExecutionAuditCleanupResponse,
    ExecutionAuditResponse,
    HealthResponse,
    MaintenanceStatusResponse,
    ReadinessResponse,
    RoutingProfilesResponse,
    SessionClearResponse,
    SessionMessagesResponse,
    ToolsResponse,
)
from src.core.settings import settings
from src.embeddings.base import (
    EmbeddingProviderError,
    EmbeddingValidationError,
)
from src.ingestion.authorized_service import (
    DocumentIngestionAuthorizationError,
)
from src.ingestion.base import (
    IngestionStoreError,
    IngestionValidationError,
)
from src.ingestion.runtime import (
    authorized_document_ingestion_service,
)
from src.llm.router import model_router
from src.observability.execution_audit import (
    ExecutionAuditRepositoryError,
    ExecutionAuditValidationError,
)
from src.observability.runtime import execution_audit_repository
from src.security.base import Principal
from src.tools.runtime import (
    connector_lifecycle,
    connector_registry,
    tool_registry,
    tool_security_registrations,
)

_api_logger = logging.getLogger(__name__)


def _log_connector_lifecycle_failure(
    phase: str,
) -> None:
    safe_phase = (
        phase
        if phase
        in {
            "startup",
            "shutdown",
        }
        else "unknown"
    )

    _api_logger.error(
        "Connector lifecycle operation failed.",
        extra={
            "diagnostic_code": ("connector_lifecycle_" + safe_phase + "_failed"),
        },
    )


@asynccontextmanager
async def lifespan(
    _app: FastAPI,
):
    try:
        validate_deployment_configuration()
    except DeploymentConfigurationError:
        _api_logger.error(
            "Deployment configuration validation failed.",
            extra={
                "diagnostic_code": ("deployment_configuration_invalid"),
            },
        )
        raise

    try:
        connector_lifecycle.start()
    except ConnectorLifecycleError:
        _log_connector_lifecycle_failure("startup")
        raise

    try:
        yield
    finally:
        try:
            connector_lifecycle.close()
        except ConnectorLifecycleError:
            _log_connector_lifecycle_failure("shutdown")
            raise


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Artificial Intelligence Operating System",
    lifespan=lifespan,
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
    "/documents/ingest",
    response_model=DocumentIngestResponse,
)
def ingest_document(
    request: DocumentIngestRequest,
    principal: Annotated[
        Principal,
        Depends(document_ingest_principal),
    ],
):
    try:
        document_ids = authorized_document_ingestion_service.ingest_document(
            principal=principal,
            source_key=request.source_key,
            text=request.text,
        )
    except (
        IngestionValidationError,
        EmbeddingValidationError,
    ) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except DocumentIngestionAuthorizationError as exc:
        raise HTTPException(
            status_code=403,
            detail="Operation is not authorized.",
        ) from exc
    except (
        IngestionStoreError,
        EmbeddingProviderError,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail="Document ingestion is unavailable.",
        ) from exc

    return DocumentIngestResponse(
        document_ids=list(document_ids),
    )


@app.post(
    "/chat",
    response_model=ChatResponse,
    response_model_exclude_none=True,
)
def chat(
    request: ChatRequest,
    principal: Annotated[
        Principal,
        Depends(chat_principal),
    ],
):
    try:
        return engine.chat(
            request.message,
            profile=request.profile,
            session_id=request.session_id,
            principal=principal,
            **({"rag": True} if request.rag else {}),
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
        Depends(agent_principal),
    ],
):
    try:
        return engine.run_agent(
            agent_name,
            request.message,
            session_id=request.session_id,
            context=request.context,
            principal=principal,
            **({} if request.approval_id is None else {"approval_id": request.approval_id}),
        )
    except AIEngineInputError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except AIEngineApprovalRequiredError as exc:
        detail: object = str(exc)

        if exc.approval_id is not None:
            detail = {
                "message": str(exc),
                "approval_id": exc.approval_id,
            }

        raise HTTPException(
            status_code=409,
            detail=detail,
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
)
def session_messages(
    session_id: str,
    principal: Annotated[
        Principal,
        Depends(session_read_principal),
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
)
def clear_session(
    session_id: str,
    principal: Annotated[
        Principal,
        Depends(session_delete_principal),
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


@app.post(
    "/approvals/{approval_id}/approve",
)
def approve_tool_execution(
    approval_id: str,
    principal: Annotated[
        Principal,
        Depends(approval_principal),
    ],
):
    try:
        approval = approval_repository.approve(
            approval_id=approval_id,
            decided_by_subject=(principal.subject),
        )
    except ApprovalValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail=("Invalid approval request."),
        ) from exc
    except ApprovalDecisionError as exc:
        raise HTTPException(
            status_code=409,
            detail=("Approval decision is not available."),
        ) from exc
    except ApprovalRepositoryError as exc:
        raise HTTPException(
            status_code=503,
            detail=("Approval service is unavailable."),
        ) from exc

    return {
        "approval_id": (approval.approval_id),
        "status": approval.status.value,
    }


@app.post(
    "/approvals/{approval_id}/reject",
)
def reject_tool_execution(
    approval_id: str,
    principal: Annotated[
        Principal,
        Depends(approval_principal),
    ],
):
    try:
        approval = approval_repository.reject(
            approval_id=approval_id,
            decided_by_subject=(principal.subject),
        )
    except ApprovalValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail=("Invalid approval request."),
        ) from exc
    except ApprovalDecisionError as exc:
        raise HTTPException(
            status_code=409,
            detail=("Approval decision is not available."),
        ) from exc
    except ApprovalRepositoryError as exc:
        raise HTTPException(
            status_code=503,
            detail=("Approval service is unavailable."),
        ) from exc

    return {
        "approval_id": (approval.approval_id),
        "status": approval.status.value,
    }


@app.get(
    "/approvals",
    response_model=ApprovalsResponse,
)
def list_approvals(
    principal: Annotated[
        Principal,
        Depends(approval_read_principal),
    ],
    limit: int = 50,
):
    try:
        approvals = approval_repository.list_recent(limit=limit)
    except ApprovalValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail=("Invalid approval query."),
        ) from exc
    except ApprovalRepositoryError as exc:
        raise HTTPException(
            status_code=503,
            detail=("Approval service is unavailable."),
        ) from exc

    return {
        "approvals": [
            {
                "approval_id": (approval.approval_id),
                "requester_subject": (approval.requester_subject),
                "tool_name": (approval.tool_name),
                "session_id": (approval.session_id),
                "status": (approval.status.value),
                "decided_by_subject": (approval.decided_by_subject),
                "created_at": (approval.created_at),
                "expires_at": (approval.expires_at),
                "decided_at": (approval.decided_at),
                "consumed_at": (approval.consumed_at),
            }
            for approval in approvals
        ]
    }


@app.post(
    "/approvals/cleanup",
    response_model=ApprovalCleanupResponse,
)
def cleanup_approvals(
    principal: Annotated[
        Principal,
        Depends(approval_maintenance_principal),
    ],
):
    try:
        deleted = approval_repository.purge_terminal(
            retention_seconds=(settings.APPROVAL_RETENTION_SECONDS)
        )
    except ApprovalValidationError as exc:
        raise HTTPException(
            status_code=503,
            detail=("Approval maintenance configuration is invalid."),
        ) from exc
    except ApprovalRepositoryError as exc:
        raise HTTPException(
            status_code=503,
            detail=("Approval service is unavailable."),
        ) from exc

    return {
        "deleted": deleted,
        "retention_seconds": (settings.APPROVAL_RETENTION_SECONDS),
    }


@app.get(
    "/connectors",
    response_model=ConnectorsResponse,
    dependencies=[Depends(inventory_principal)],
)
def connectors():
    try:
        records = build_connector_inventory(
            connector_registry,
            connector_lifecycle,
            tool_security_registrations,
        )
    except ConnectorOperationsError as exc:
        raise HTTPException(
            status_code=503,
            detail=("Connector inventory is unavailable."),
        ) from exc

    return {
        "connectors": [
            {
                "name": record.name,
                "lifecycle": (record.lifecycle),
                "tool_name": (record.tool_name),
                "category": (record.category),
                "risk": record.risk,
            }
            for record in records
        ]
    }


@app.get(
    "/ready",
    response_model=ReadinessResponse,
)
def ready():
    dependencies = engine.dependency_readiness()

    connectors = connector_readiness(
        connector_registry,
        connector_lifecycle,
        tool_security_registrations,
    )

    if not dependencies.ready or not connectors.ready:
        raise HTTPException(
            status_code=503,
            detail="Service is not ready.",
        )

    return {
        "status": "ready",
        "connectors_registered": (connectors.registered),
        "connectors_started": (connectors.started),
    }


@app.get(
    "/maintenance/status",
    response_model=MaintenanceStatusResponse,
    dependencies=[Depends(inventory_principal)],
)
def maintenance_status():
    try:
        approval_eligible = approval_repository.count_purge_eligible(
            retention_seconds=(settings.APPROVAL_RETENTION_SECONDS)
        )

        execution_eligible = execution_audit_repository.count_cleanup_eligible(
            retention_days=(settings.EXECUTION_AUDIT_RETENTION_DAYS)
        )
    except (
        ApprovalValidationError,
        ApprovalRepositoryError,
        ExecutionAuditValidationError,
        ExecutionAuditRepositoryError,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail=("Maintenance status is unavailable."),
        ) from exc

    return {
        "approval_retention_seconds": (settings.APPROVAL_RETENTION_SECONDS),
        "approval_eligible_count": (approval_eligible),
        "execution_retention_days": (settings.EXECUTION_AUDIT_RETENTION_DAYS),
        "execution_eligible_count": (execution_eligible),
    }


@app.get(
    "/executions",
    response_model=(ExecutionAuditResponse),
    dependencies=[Depends(inventory_principal)],
)
def list_executions(
    limit: int = 50,
    execution_id: str | None = None,
):
    try:
        records = execution_audit_repository.list_recent(
            limit=limit,
            execution_id=(execution_id),
        )
    except ExecutionAuditValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail=("Invalid execution audit query."),
        ) from exc
    except ExecutionAuditRepositoryError as exc:
        raise HTTPException(
            status_code=503,
            detail=("Execution audit service is unavailable."),
        ) from exc

    return {
        "executions": [
            {
                "execution_id": (record.execution_id),
                "component": (record.component),
                "component_name": (record.component_name),
                "outcome": (record.outcome),
                "duration_ms": (record.duration_ms),
                "error_type": (record.error_type),
                "policy_decision": (record.policy_decision),
                "policy_source": (record.policy_source),
                "created_at": (record.created_at),
            }
            for record in records
        ]
    }


@app.post(
    "/executions/cleanup",
    response_model=(ExecutionAuditCleanupResponse),
)
def cleanup_execution_audit(
    principal: Annotated[
        Principal,
        Depends(execution_maintenance_principal),
    ],
):
    try:
        deleted = execution_audit_repository.cleanup(
            retention_days=(settings.EXECUTION_AUDIT_RETENTION_DAYS)
        )
    except ExecutionAuditValidationError as exc:
        raise HTTPException(
            status_code=503,
            detail=("Execution audit maintenance configuration is invalid."),
        ) from exc
    except ExecutionAuditRepositoryError as exc:
        raise HTTPException(
            status_code=503,
            detail=("Execution audit service is unavailable."),
        ) from exc

    return {
        "deleted": deleted,
        "retention_days": (settings.EXECUTION_AUDIT_RETENTION_DAYS),
    }
