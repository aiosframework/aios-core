from fastapi import FastAPI, HTTPException

from src.core.engine import AIEngineError, AIEngineInputError, engine
from src.core.models import ChatRequest, ChatResponse, HealthResponse
from src.core.settings import settings

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Artificial Intelligence Operating System",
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


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        return engine.chat(
            request.message,
            profile=request.profile,
        )
    except AIEngineInputError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except AIEngineError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc
