from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from src.core.settings import settings


class HealthResponse(BaseModel):
    engine: str
    agents: int
    memory: str
    llm: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    profile: str = Field(default="free", min_length=1, max_length=50)
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
    )
    rag: bool = False


class ChatSource(BaseModel):
    label: str
    source_key: str


class ChatResponse(BaseModel):
    session_id: str
    model: str
    response: str
    sources: list[ChatSource] | None = None


class RoutingProfile(BaseModel):
    model: str
    description: str


class RoutingProfilesResponse(BaseModel):
    profiles: dict[str, RoutingProfile]


class SessionMessage(BaseModel):
    role: str
    content: str


class SessionMessagesResponse(BaseModel):
    session_id: str
    messages: list[SessionMessage]


class SessionClearResponse(BaseModel):
    session_id: str
    status: str


class AgentsResponse(BaseModel):
    agents: list[str]


class AgentRunRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=20000,
    )
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
    )
    approval_id: str | None = None
    context: dict[str, object] = Field(default_factory=dict)


class AgentRunResponse(BaseModel):
    response: str
    metadata: dict[str, object]


class ToolSummary(BaseModel):
    name: str
    description: str


class ToolsResponse(BaseModel):
    tools: list[ToolSummary]


class ApprovalAuditItem(BaseModel):
    approval_id: str
    requester_subject: str
    tool_name: str
    session_id: str | None
    status: str
    decided_by_subject: str | None
    created_at: datetime
    expires_at: datetime
    decided_at: datetime | None
    consumed_at: datetime | None


class ApprovalsResponse(BaseModel):
    approvals: list[ApprovalAuditItem]


class ApprovalCleanupResponse(BaseModel):
    deleted: int
    retention_seconds: int


class ConnectorInventoryItem(BaseModel):
    name: str
    lifecycle: str
    tool_name: str
    category: str
    risk: str


class ConnectorsResponse(BaseModel):
    connectors: list[ConnectorInventoryItem]


class ReadinessResponse(BaseModel):
    status: str
    connectors_registered: int
    connectors_started: int


class ExecutionAuditItem(BaseModel):
    execution_id: str
    component: str
    component_name: str
    outcome: str
    duration_ms: float
    error_type: str | None
    policy_decision: str | None
    policy_source: str | None
    created_at: datetime


class ExecutionAuditResponse(BaseModel):
    executions: list[ExecutionAuditItem]


class ExecutionAuditCleanupResponse(BaseModel):
    deleted: int
    retention_days: int


class MaintenanceStatusResponse(BaseModel):
    approval_retention_seconds: int
    approval_eligible_count: int
    execution_retention_days: int
    execution_eligible_count: int


class DocumentIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_key: str = Field(
        min_length=1,
        max_length=settings.RAG_MAX_SOURCE_KEY_CHARS,
    )
    text: str = Field(
        min_length=1,
        max_length=settings.RAG_MAX_DOCUMENT_CHARS,
    )


class DocumentIngestResponse(BaseModel):
    document_ids: list[str]
