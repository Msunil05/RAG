from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

from app.config import COLLECTIONS, redact_secret
from app.pipeline import answer_question
from app.store import index_ready

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="RAG Knowledge Assistant")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))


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
