from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    engine: str
    agents: int
    memory: str
    llm: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)


class ChatResponse(BaseModel):
    model: str
    response: str
