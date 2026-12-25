from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

from app.backend.config import COLLECTIONS, redact_secret
from app.backend.embeddings import preload_query_models
from app.backend.pipeline import answer_question
from app.backend.retrieve import warmup_retrieval
from app.backend.store import index_ready, preload_indexes

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
app = FastAPI(title="RAG Knowledge Assistant")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
templates = Jinja2Templates(directory=str(FRONTEND_DIR))


@app.on_event("startup")
def warmup() -> None:
    preload_indexes(list(COLLECTIONS))
    preload_query_models()
    warmup_retrieval()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    context: str = Field(default="", max_length=500)


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/status")
def status() -> dict:
    return {
        "collections": {
            key: {"label": value["label"], "ready": index_ready(key), "authority": value["authority"]}
            for key, value in COLLECTIONS.items()
        }
    }


@app.post("/api/ask")
def ask(payload: AskRequest) -> dict:
    try:
        return answer_question(payload.question, payload.context)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=redact_secret(str(exc))) from exc
