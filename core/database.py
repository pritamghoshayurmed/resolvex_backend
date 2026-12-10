from collections.abc import AsyncGenerator
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from core.config import get_settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def normalize_async_database_url(url: str) -> str:
    """Normalize Neon/PostgreSQL connection strings for SQLAlchemy + asyncpg.

    Handles copied ``psql '...'`` wrappers and translates ``sslmode`` /
    ``channel_binding`` query parameters into ``asyncpg``-compatible options.
    """
    cleaned = url.strip()
    if cleaned.startswith("psql "):
        cleaned = cleaned[5:].strip().strip("'\"")

    if cleaned.startswith("postgresql://"):
        cleaned = cleaned.replace("postgresql://", "postgresql+asyncpg://", 1)
    elif cleaned.startswith("postgres://"):
        cleaned = cleaned.replace("postgres://", "postgresql+asyncpg://", 1)

    parsed = urlparse(cleaned)
    query_params = []
    has_ssl = False
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        if key == "channel_binding":
            continue
        if key == "sslmode":
            if value and value != "disable":
                query_params.append(("ssl", value))
                has_ssl = True
            continue
        if key == "ssl":
            has_ssl = True
        query_params.append((key, value))

    if not has_ssl and "neon.tech" in (parsed.hostname or ""):
        query_params.append(("ssl", "require"))

    return urlunparse(parsed._replace(query=urlencode(query_params)))


_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """Lazily create and return the async SQLAlchemy engine for Neon PostgreSQL."""
    global _engine
    if _engine is None:
        settings = get_settings()
        if not settings.database_url:
            raise RuntimeError("DATABASE_URL is not configured.")
        _engine = create_async_engine(
            normalize_async_database_url(settings.database_url),
            echo=settings.debug,
            pool_pre_ping=True,
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the async session maker bound to the Neon engine."""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding an async database session."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


async def check_database_health() -> bool:
    """Run a lightweight connectivity check against Neon PostgreSQL."""
    settings = get_settings()
    if not settings.database_url:
        return False
    engine = get_engine()
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    return True
