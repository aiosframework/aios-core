from pydantic import BaseModel, Field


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


class ChatResponse(BaseModel):
    session_id: str
    model: str
    response: str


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
