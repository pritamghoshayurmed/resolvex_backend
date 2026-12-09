# ResolveX Backend

Modular FastAPI backend for ResolveX.

## Structure

```text
Backend/
├── core/                  # Shared config and Neon PostgreSQL database setup
├── rag/                   # OOP document loading, chunking, embeddings, S3 Vectors
├── auth/                  # Dashboard sign-up / sign-in / JWT auth
├── tickets/               # Human handoff ticket creation & management
├── analytics/             # Agent usage & analytics tracking
├── agent_builder/         # Agent CRUD & orchestration
│   ├── chat_agent/        # LangGraph chat agent + embeddable widget endpoints
│   └── voice_agent/       # LiveKit voice agent
├── main.py                # FastAPI entrypoint
├── pyproject.toml         # Dependencies (managed with uv)
└── .env.example           # Environment variables template
```

## Setup

```powershell
cd Backend
uv sync
Copy-Item .env.example .env
uv run uvicorn main:app --reload
```
