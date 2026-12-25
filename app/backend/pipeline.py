from __future__ import annotations

from typing import Any

from app.backend.config import COLLECTIONS, claude_api_key
from app.backend.debug import Trace
from app.backend.diagnose import diagnose_query
from app.backend.generate import NOT_FOUND_ANSWER, check_claims, generate_answer
from app.backend.retrieve import hybrid_search, rerank_candidates, rrf_merge, select_evidence
from app.backend.store import index_ready


def answer_question(question: str, context: str = "") -> dict[str, Any]:
    trace = Trace("query")
    question = (question or "").strip()
    context = (context or "").strip()
    try:
        return _answer_question(question, context, trace)
    except Exception:
        trace.save()
        raise


def _answer_question(question: str, context: str, trace: Trace) -> dict[str, Any]:
    ready = [collection_id for collection_id in COLLECTIONS if index_ready(collection_id)]

    with trace.span(
        "request_validate",
        "Fix the request: keep the question non-empty, and query only an ingested index.",
    ) as stage:
        if not question:
            stage["status"] = "FAIL"
            stage["summary"] = "Question is empty"
            raise ValueError(stage["summary"])
        if not ready:
            stage["status"] = "FAIL"
            stage["summary"] = "No ingested index found"
            stage["fix_hint"] = "Run: python -m app.backend.ingest --collection northbridge && python -m app.backend.ingest --collection dwp"
            raise FileNotFoundError(stage["summary"])
        if not claude_api_key():
            stage["status"] = "FAIL"
            stage["summary"] = "Claude API key is missing"
            stage["fix_hint"] = "Save ANTHROPIC_API_KEY in the .env file. Do not put the key in the UI or source code."
            raise RuntimeError(stage["summary"])
        stage["details"] = {
            "collections_searched": ready,
            "question": question,
            "context": context,
        }
        stage["summary"] = "Request accepted"

    search_query = question if not context else f"{question}\nContext: {context}"
    retrieved = hybrid_search(search_query, trace)
    fused = rrf_merge(retrieved["dense"], retrieved["sparse"], trace)
    ranked = rerank_candidates(question, fused, retrieved["chunks"], trace)
    evidence = select_evidence(ranked, retrieved["chunks"], trace)
    generated = generate_answer(question, context, evidence, trace)
    checked = check_claims(generated["answer"], evidence, trace)
    if checked["unsupported_citations"]:
        generated["answer"] = NOT_FOUND_ANSWER
        generated["mode"] = "rejected_ungrounded"

    diagnosis = diagnose_query(
        question=question,
        answer=generated["answer"],
        claims=generated.get("grounded_claims") or [],
        evidence=evidence,
        dense=retrieved["dense"],
        sparse=retrieved["sparse"],
        fused=fused,
        ranked=ranked,
        chunks=retrieved["chunks"],
        generated=generated,
        checked=checked,
        trace=trace,
    )
    trace.meta = {
        "question": question,
        "answer": generated["answer"],
        "generation_mode": generated["mode"],
        "model": generated["model"],
        "likely_stage": diagnosis["likely_stage"],
        "likely_reason": diagnosis["likely_reason"],
    }
    trace.save()

    return {"answer": _ui_answer(generated)}


def _ui_answer(generated: dict[str, Any]) -> str:
    if generated.get("mode") in {"insufficient_evidence", "rejected_ungrounded"}:
        return NOT_FOUND_ANSWER
    claims = generated.get("grounded_claims") or []
    quotes = [str(claim.get("quote") or "").strip() for claim in claims]
    quotes = [quote for quote in quotes if quote]
    if not quotes:
        return NOT_FOUND_ANSWER
    return "\n\n".join(quotes)
