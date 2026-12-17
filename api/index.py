"""FastAPI backend for Vercel Serverless deployment of Smart Career & Resume Coach."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.agent import CareerCoachAgent, format_api_error
from src.config import load_config
from src.offline_coach import LocalResumeVectorStore, OfflineCareerCoachAgent
from src.rag import ResumeVectorStore, extract_text_from_bytes

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "sample_data"

app = FastAPI(title="Smart Career & Resume Coach API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    query: str = Field(..., min_length=1)
    resume_text: str = Field(..., min_length=10)
    job_description: str = ""
    api_key: str = ""
    model: str = "gpt-4o-mini"
    mode: str = "auto"  # "auto" | "offline" | "openai"
    chat_history: list[dict[str, str]] = Field(default_factory=list)


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(ROOT_DIR / "public" / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    cfg = load_config()
    return {
        "status": "ok",
        "env_api_key_configured": bool(cfg.openai_api_key),
        "offline_mode_available": True,
        "default_model": cfg.chat_model,
    }


@app.get("/api/sample")
def get_sample_data() -> dict[str, str]:
    resume_path = SAMPLE_DIR / "sample_resume.txt"
    jd_path = SAMPLE_DIR / "sample_jd.txt"
    return {
        "resume_text": resume_path.read_text(encoding="utf-8") if resume_path.exists() else "",
        "job_description": jd_path.read_text(encoding="utf-8") if jd_path.exists() else "",
    }


@app.post("/api/extract-pdf")
async def extract_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        raw = await file.read()
        text = extract_text_from_bytes(raw, file.filename or "resume.pdf")
        return {"filename": file.filename, "text": text, "length": len(text)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to parse file: {exc}") from exc


def _run_offline(req: AnalyzeRequest, note: str = "") -> dict[str, Any]:
    local_vs = LocalResumeVectorStore()
    chunk_count = local_vs.index_text(req.resume_text)
    agent = OfflineCareerCoachAgent(
        vector_store=local_vs,
        resume_text=req.resume_text,
        job_description=req.job_description,
    )
    resp = agent.run(req.query, chat_history=req.chat_history)
    answer = f"> ℹ️ {note}\n\n{resp.answer}" if note else resp.answer
    return {
        "answer": answer,
        "tool_calls": resp.tool_calls,
        "chunk_count": chunk_count,
        "chunks": local_vs.chunks,
        "engine": "offline-rag",
    }


@app.post("/api/analyze")
def analyze_resume(req: AnalyzeRequest) -> dict[str, Any]:
    cfg = load_config(override_api_key=req.api_key or None, override_model=req.model or None)
    mode = req.mode.lower().strip()

    if mode == "offline" or (mode == "auto" and not cfg.openai_api_key):
        return _run_offline(req)

    if not cfg.openai_api_key:
        raise HTTPException(
            status_code=400,
            detail="OpenAI API key is missing. Switch to Free Offline Mode or provide OPENAI_API_KEY.",
        )

    try:
        vs = ResumeVectorStore(api_key=cfg.openai_api_key, embedding_model=cfg.embedding_model)
        chunk_count = vs.index_text(req.resume_text)
        agent = CareerCoachAgent(
            api_key=cfg.openai_api_key,
            model_name=cfg.chat_model,
            vector_store=vs,
            resume_text=req.resume_text,
            job_description=req.job_description,
        )
        resp = agent.run(req.query, chat_history=req.chat_history)
        return {
            "answer": resp.answer,
            "tool_calls": resp.tool_calls,
            "chunk_count": chunk_count,
            "chunks": vs.chunks,
            "engine": f"openai ({cfg.chat_model})",
        }
    except Exception as exc:
        err_msg = format_api_error(exc)
        if mode == "auto":
            return _run_offline(
                req,
                note=f"OpenAI API issue ({err_msg}) — automatically switched to **Free Offline RAG Mode**.",
            )
        raise HTTPException(status_code=500, detail=err_msg) from exc
