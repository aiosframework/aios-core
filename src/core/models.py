from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    engine: str
    agents: int
    memory: str
    llm: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    profile: str = Field(default="free", min_length=1, max_length=50)


class ChatResponse(BaseModel):
    model: str
    response: str


class RoutingProfile(BaseModel):
    model: str
    description: str


class RoutingProfilesResponse(BaseModel):
    profiles: dict[str, RoutingProfile]
