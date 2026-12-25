from __future__ import annotations

import json
import re
from typing import Any

import httpx

from app.backend.config import CLAUDE_API_URL, CLAUDE_API_VERSION, claude_api_key, claude_model, redact_secret
from app.backend.debug import Trace

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where",
    "which", "who", "whom", "whose", "are", "was", "were", "been", "being", "have",
    "has", "had", "does", "did", "can", "could", "should", "would", "will", "may",
    "might", "must", "shall", "into", "about", "than", "then", "them", "they",
    "their", "there", "these", "those", "your", "you", "our", "out", "not", "any",
    "all", "how", "why", "its", "his", "her", "she", "him",
}
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
NOT_FOUND_ANSWER = "Information is not found"


def generate_answer(
    question: str,
    context: str,
    evidence: list[dict[str, Any]],
    trace: Trace,
) -> dict[str, Any]:
    prompt = _build_prompt(question, context, evidence)
    with trace.span(
        "llm_generate",
        "If the answer contains text that is not in the retrieved documents, the generation stage is at fault.",
    ) as stage:
        model = claude_model()
        raw = ""
        parsed: dict[str, Any] | None = None
        raw = _call_claude(prompt)
        parsed = _parse_json(raw)

        grounded = _accurate_claims(_ground_claims(parsed, evidence) if parsed else [], question)
        if grounded:
            answer = _assemble_quote_answer(grounded)
            mode = "grounded_quotes"
            status_note = f"Assembled {len(grounded)} document quotes with {model}"
            claims = grounded
        else:
            answer = NOT_FOUND_ANSWER
            mode = "insufficient_evidence"
            status_note = "No grounded document passage answered the question"
            stage["status"] = "WARN"
            stage["fix_hint"] = "Inspect retrieval. If the needed clause is missing, the bug is earlier than generation."
            claims = []

        stage["details"] = {
            "model": model,
            "mode": mode,
            "provider": "claude",
            "raw_preview": redact_secret(raw[:500]),
            "raw_output": redact_secret(raw),
            "grounded_claim_count": len(claims),
            "answer_preview": answer[:500],
            "answer": answer,
        }
        stage["summary"] = status_note
        return {
            "answer": answer,
            "model": model,
            "mode": mode,
            "grounded_claims": claims,
        }


def check_claims(answer: str, evidence: list[dict[str, Any]], trace: Trace) -> dict[str, Any]:
    with trace.span(
        "claim_citation_check",
        "If the displayed answer includes wording that is not in the evidence pack, generation is hallucinating.",
    ) as stage:
        evidence_blob = _normalize(" ".join(item["text"] for item in evidence))
        quotes = re.findall(r"“([^”]+)”|\"([^\"]+)\"", answer)
        extracted = [q[0] or q[1] for q in quotes]
        unsupported_quotes = [
            quote for quote in extracted if _normalize(quote) not in evidence_blob
        ]
        citations = [
            {
                "evidence_id": e["evidence_id"],
                "document_id": e["document_id"],
                "page": e["page"],
                "clause": e["clause"],
                "excerpt": e["text"][:400],
            }
            for e in evidence
        ]
        stage["details"] = {
            "quoted_passages": extracted,
            "unsupported_quotes": unsupported_quotes,
            "evidence_citations": citations,
            "insufficient": answer == NOT_FOUND_ANSWER or answer.startswith("INSUFFICIENT_EVIDENCE"),
        }
        if unsupported_quotes:
            stage["status"] = "FAIL"
            stage["summary"] = "Answer quoted text that is not in the retrieved documents"
            stage["fix_hint"] = "Reject the generated answer. Keep only exact document quotes."
        elif answer == NOT_FOUND_ANSWER or answer.startswith("INSUFFICIENT_EVIDENCE"):
            stage["summary"] = "No document quote was available; refused to invent an answer"
        else:
            stage["summary"] = "Every quoted passage is present in the retrieved documents"
        return {
            "citations": citations,
            "unsupported_citations": unsupported_quotes,
            "needs_clarification": False,
        }


def _call_claude(prompt: str) -> str:
    api_key = claude_api_key()
    if not api_key:
        raise RuntimeError("Claude API key is missing. Save ANTHROPIC_API_KEY in the .env file.")

    payload = {
        "model": claude_model(),
        "max_tokens": 2048,
        "system": (
            "Copy answers only from the supplied evidence. "
            "Each quote must be an exact contiguous passage from one evidence item. "
            "Use only passages that directly and accurately answer the question. "
            "Include every passage required for a complete accurate answer. "
            "Do not paraphrase, summarize from memory, or add facts. "
            "Return JSON only. "
            "If the evidence does not answer the question, return "
            "{\"status\":\"INSUFFICIENT_EVIDENCE\",\"claims\":[]}."
        ),
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": CLAUDE_API_VERSION,
        "content-type": "application/json",
    }
    try:
        with httpx.Client(timeout=120.0) as client:
            response = client.post(CLAUDE_API_URL, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"Claude API request failed with status {exc.response.status_code}") from None
    except httpx.HTTPError:
        raise RuntimeError("Claude API request failed") from None

    parts = []
    for block in data.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
    return redact_secret("".join(parts).strip())


def _parse_json(raw: str) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        match = JSON_RE.search(raw)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None


def _ground_claims(parsed: dict[str, Any] | None, evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not parsed or str(parsed.get("status", "")).upper() == "INSUFFICIENT_EVIDENCE":
        return []
    by_id = {item["evidence_id"]: item for item in evidence}
    grounded = []
    for claim in parsed.get("claims") or []:
        evidence_id = str(claim.get("evidence_id") or "")
        quote = str(claim.get("quote") or "").strip()
        item = by_id.get(evidence_id)
        if not item or len(quote) < 20:
            continue
        if _normalize(quote) not in _normalize(item["text"]):
            continue
        grounded.append(
            {
                "evidence_id": evidence_id,
                "document_id": item["document_id"],
                "page": item["page"],
                "clause": item["clause"],
                "quote": quote,
            }
        )
    return grounded


def _accurate_claims(claims: list[dict[str, Any]], question: str) -> list[dict[str, Any]]:
    query_tokens = _tokens(question)
    accurate = []
    seen = set()
    for claim in claims:
        quote = str(claim.get("quote") or "").strip()
        key = _normalize(quote)
        if not quote or key in seen:
            continue
        if query_tokens and not (query_tokens & _tokens(quote)):
            continue
        seen.add(key)
        accurate.append(claim)
    return accurate


def _extractive_quotes(question: str, evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    query_tokens = _tokens(question)
    scored: list[tuple[int, dict[str, Any]]] = []
    for item in evidence:
        for sentence in _sentences(item["text"]):
            overlap = len(query_tokens & _tokens(sentence))
            if overlap <= 0 or len(sentence) < 20:
                continue
            scored.append(
                (
                    overlap,
                    {
                        "evidence_id": item["evidence_id"],
                        "document_id": item["document_id"],
                        "page": item["page"],
                        "clause": item["clause"],
                        "quote": sentence,
                    },
                )
            )
    scored.sort(key=lambda pair: (-pair[0], pair[1]["evidence_id"]))
    selected = []
    seen = set()
    for _, claim in scored:
        key = _normalize(claim["quote"])
        if key in seen:
            continue
        seen.add(key)
        selected.append(claim)
        if len(selected) >= 4:
            break
    return selected


def _assemble_quote_answer(claims: list[dict[str, Any]]) -> str:
    lines = ["Answer from the documents only:", ""]
    for claim in claims:
        clause = claim["clause"] or "n/a"
        lines.append(f"“{claim['quote']}”")
        lines.append(
            f"Source: {claim['document_id']}, page {claim['page']}, clause {clause} ({claim['evidence_id']})"
        )
        lines.append("")
    return "\n".join(lines).strip()


def _build_prompt(question: str, context: str, evidence: list[dict[str, Any]]) -> str:
    blocks = []
    for item in evidence:
        clause = item["clause"] or "n/a"
        blocks.append(
            f"[{item['evidence_id']}] {item['document_id']} | page {item['page']} | clause {clause}\n{item['text']}"
        )
    return (
        f"Question: {question}\n"
        f"Context: {context or '(none)'}\n\n"
        "Evidence:\n"
        + "\n\n".join(blocks)
        + "\n\nReturn JSON only: "
        '{"status":"ANSWERED"|"INSUFFICIENT_EVIDENCE","claims":[{"evidence_id":"E1","quote":"exact passage copied from that evidence item"}]}. '
        "Use at most 6 claims. Copy quotes exactly. Do not invent text. "
        "Quote every passage needed for a complete accurate answer. "
        "If the evidence does not contain the answer, return INSUFFICIENT_EVIDENCE."
    )


def _sentences(text: str) -> list[str]:
    parts = [part.strip(" -\t") for part in SENTENCE_RE.split(text) if part.strip()]
    return parts or [text.strip()]


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token not in STOPWORDS and len(token) > 2}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()
