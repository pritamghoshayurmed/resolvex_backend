from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from core.config import get_settings
from core.database import check_database_health
from rag.router import router as rag_router

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    debug=settings.debug,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(rag_router)


@app.get("/health", tags=["system"])
async def health_check() -> dict[str, str | bool]:
    """Basic health endpoint for server and database readiness."""
    db_configured = bool(settings.database_url)
    db_connected = False
    if db_configured:
        try:
            db_connected = await check_database_health()
        except (SQLAlchemyError, OSError):
            db_connected = False

    return {
        "status": "ok",
        "environment": settings.app_env,
        "database_configured": db_configured,
        "database_connected": db_connected,
    }
