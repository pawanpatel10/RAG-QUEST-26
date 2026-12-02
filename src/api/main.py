"""FastAPI backend and Web UI server for the MWI Hallucination-Resistant RAG Agent."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agent.llm_client import FREE_PROVIDERS, check_ollama_available, resolve_llm_config
from src.agent.rag_agent import MWIRagAgent
from src.config import settings
from src.ingestion.index_builder import build_index
from src.retrieval.hybrid_retriever import HybridRetriever
from src.tools.log_tool import list_log_files

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

retriever = HybridRetriever()
agent = MWIRagAgent(retriever=retriever)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure index exists and warm up retriever on startup
    try:
        retriever.ensure_loaded()
    except Exception as exc:
        print(f"[startup] Index warm-up deferred: {exc}")
    yield


app = FastAPI(
    title="MWI Hallucination-Resistant RAG Agent",
    description="Hybrid RAG + Read-only Enterprise Tools + Citation & Grounding Verification",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    provider: str | None = None
    api_key: str | None = None
    model: str | None = None
    enabled_sources: list[str] = Field(
        default_factory=lambda: ["documents", "sql", "logs", "emails", "slack"]
    )
    history: list[ChatMessage] = Field(default_factory=list)


class IngestRequest(BaseModel):
    include_comms: bool = True
    force: bool = True


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    return FileResponse(index_file)


@app.get("/api/health")
def health() -> dict[str, Any]:
    manifest_path = settings.storage_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else None
    )
    return {
        "status": "ok",
        "dataset_exists": settings.dataset_dir.exists(),
        "index_ready": manifest is not None,
        "manifest": manifest,
        "ollama_running": check_ollama_available(),
    }


@app.get("/api/providers")
def get_providers() -> dict[str, Any]:
    ollama_up = check_ollama_available()
    providers = []
    for p in FREE_PROVIDERS:
        item = dict(p)
        cfg = resolve_llm_config(provider=p["id"])
        item["configured_in_env"] = bool(cfg.api_key) if p["id"] in {"gemini", "groq", "openrouter"} else True
        if p["id"] == "ollama":
            item["available"] = ollama_up
        providers.append(item)
    default_cfg = resolve_llm_config()
    return {
        "default_provider": default_cfg.provider,
        "providers": providers,
    }


@app.get("/api/documents")
def get_documents() -> dict[str, Any]:
    docs = retriever.list_documents()
    return {
        "documents": docs,
        "log_files": list_log_files(),
        "db_exists": settings.db_path.exists(),
    }


@app.post("/api/ingest")
def rebuild_index(req: IngestRequest) -> dict[str, Any]:
    try:
        manifest = build_index(include_comms=req.include_comms, force=req.force)
        retriever.ensure_loaded(force_reload=True)
        return {"status": "rebuilt", "manifest": manifest}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    cfg = resolve_llm_config(provider=req.provider, api_key=req.api_key, model=req.model)
    if cfg.provider in {"gemini", "groq", "openrouter"} and not cfg.api_key:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Provider '{cfg.provider}' requires an API key. "
                "Enter a free API key in the sidebar or switch to 'extractive' (no key needed) or 'ollama'."
            ),
        )
    try:
        response = agent.answer_question(
            question=req.question,
            provider=req.provider,
            api_key=req.api_key,
            model=req.model,
            enabled_sources=req.enabled_sources,
            history=[m.model_dump() for m in req.history],
        )
        return response.to_dict()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc
