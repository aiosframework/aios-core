from pydantic import BaseModel


class HealthResponse(BaseModel):
    engine: str
    agents: int
    memory: str
    llm: str
