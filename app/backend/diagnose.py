from __future__ import annotations

import re
from typing import Any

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


def diagnose_query(
    *,
    question: str,
    answer: str,
    claims: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    dense: list[dict[str, Any]],
    sparse: list[dict[str, Any]],
    fused: list[dict[str, Any]],
    ranked: list[dict[str, Any]],
    chunks: dict[str, dict[str, Any]],
    generated: dict[str, Any],
    checked: dict[str, Any],
    trace: Trace,
) -> dict[str, Any]:
    query_tokens = _tokens(question)
    used_quotes = [_normalize(claim.get("quote") or "") for claim in claims if claim.get("quote")]
    used_blob = " ".join(used_quotes)
    evidence_ids = {item["chunk_id"] for item in evidence}

    unused_evidence = []
    for item in evidence:
        unused = []
        for sentence in _sentences(item["text"]):
            if len(sentence) < 20:
                continue
            if _normalize(sentence) in used_blob:
                continue
            overlap = len(query_tokens & _tokens(sentence))
            unused.append(
                {
                    "sentence": sentence,
                    "query_overlap": overlap,
                }
            )
        if unused:
            unused_evidence.append(
                {
                    "evidence_id": item["evidence_id"],
                    "chunk_id": item["chunk_id"],
                    "document_id": item["document_id"],
                    "page": item["page"],
                    "clause": item["clause"],
                    "unused_sentences": unused,
                    "relevant_unused": [row for row in unused if row["query_overlap"] > 0],
                }
            )

    neighbors = _neighbor_chunks(evidence, chunks, query_tokens)
    dropped = _dropped_candidates(dense, sparse, fused, ranked, evidence, chunks, query_tokens)
    boundary_issues = [
        {
            "evidence_id": item["evidence_id"],
            "chunk_id": item["chunk_id"],
            "document_id": item["document_id"],
            "page": item["page"],
            **_boundary_flags(item["text"]),
            "preview": item["text"][:180],
        }
        for item in evidence
        if any(_boundary_flags(item["text"]).values())
    ]

    likely = _likely_cause(
        question=question,
        answer=answer,
        claims=claims,
        evidence=evidence,
        unused_evidence=unused_evidence,
        neighbors=neighbors,
        dropped=dropped,
        boundary_issues=boundary_issues,
        generated=generated,
        checked=checked,
        evidence_ids=evidence_ids,
        query_tokens=query_tokens,
    )

    diagnosis = {
        "likely_stage": likely["stage"],
        "likely_reason": likely["reason"],
        "fix_hint": likely["fix_hint"],
        "quoted_count": len(claims),
        "unused_evidence": unused_evidence,
        "neighbor_chunks": neighbors,
        "dropped_candidates": dropped,
        "chunk_boundary_issues": boundary_issues,
    }

    with trace.span(
        "answer_coverage",
        "Read the debug report. The first stage that lost the missing paragraph is the stage to fix.",
    ) as stage:
        stage["details"] = diagnosis
        if likely["stage"] == "none":
            stage["summary"] = "No coverage gap was detected from the retrieved evidence"
        else:
            stage["status"] = "WARN"
            stage["summary"] = likely["reason"]
            stage["fix_hint"] = likely["fix_hint"]

    report = _render_report(
        question=question,
        answer=answer,
        claims=claims,
        evidence=evidence,
        dense=dense,
        sparse=sparse,
        fused=fused,
        ranked=ranked,
        chunks=chunks,
        generated=generated,
        checked=checked,
        diagnosis=diagnosis,
        trace=trace,
    )
    trace.save_report(report)
    return diagnosis


def _likely_cause(
    *,
    question: str,
    answer: str,
    claims: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    unused_evidence: list[dict[str, Any]],
    neighbors: list[dict[str, Any]],
    dropped: list[dict[str, Any]],
    boundary_issues: list[dict[str, Any]],
    generated: dict[str, Any],
    checked: dict[str, Any],
    evidence_ids: set[str],
    query_tokens: set[str],
) -> dict[str, str]:
    if checked.get("unsupported_citations"):
        return {
            "stage": "claim_citation_check",
            "reason": "The answer quoted text that is not in the retrieved documents.",
            "fix_hint": "Keep only exact document quotes. Inspect generation output in this report.",
        }

    quoted_docs = {claim.get("document_id") for claim in claims if claim.get("document_id")}
    quoted_evidence_ids = {claim.get("evidence_id") for claim in claims if claim.get("evidence_id")}
    evidence_by_id = {item["evidence_id"]: item for item in evidence}
    same_doc_dropped = [
        item for item in dropped
        if item.get("document_id") in quoted_docs and item["query_overlap"] >= 2
    ]
    adjacent_neighbors = [
        item for item in neighbors
        if item.get("adjacent_piece") and item["chunk_id"] not in evidence_ids
    ]
    continuations = []
    for claim in claims:
        item = evidence_by_id.get(claim.get("evidence_id"))
        if not item:
            continue
        after = _text_after_quote(item["text"], claim.get("quote") or "")
        if len(after) >= 40 and query_tokens & _tokens(after):
            continuations.append(
                {
                    "evidence_id": item["evidence_id"],
                    "document_id": item["document_id"],
                    "after": after[:240],
                }
            )

    if (
        generated.get("mode") in {"insufficient_evidence", "rejected_ungrounded"}
        or answer == "Information is not found"
        or answer.startswith("INSUFFICIENT_EVIDENCE")
    ):
        strong_dropped = [item for item in dropped if item["query_overlap"] >= 2]
        if strong_dropped:
            first = strong_dropped[0]
            return {
                "stage": first["lost_at"],
                "reason": (
                    f"A related chunk was found earlier but lost at {first['lost_at']}: "
                    f"{first['document_id']} page {first['page']}."
                ),
                "fix_hint": first["fix_hint"],
            }
        strong_neighbors = [item for item in neighbors if item["query_overlap"] >= 2]
        if strong_neighbors:
            first = strong_neighbors[0]
            return {
                "stage": first["likely_stage"],
                "reason": (
                    f"A neighboring chunk from {first['document_id']} page {first['page']} "
                    "looks related but never reached the answer."
                ),
                "fix_hint": first["fix_hint"],
            }
        return {
            "stage": "hybrid_search",
            "reason": "No grounded document passage answered the question.",
            "fix_hint": "Inspect dense and sparse hits. If the needed clause is absent, the bug is search or indexing.",
        }

    quoted_boundary = [
        item for item in boundary_issues
        if item["evidence_id"] in quoted_evidence_ids and item.get("ends_mid_sentence")
    ]
    if quoted_boundary and adjacent_neighbors:
        first = adjacent_neighbors[0]
        return {
            "stage": "chunk",
            "reason": (
                "The quoted evidence ends mid-sentence, and the next piece of the same block "
                f"was not used: {first['document_id']} page {first['page']}."
            ),
            "fix_hint": "Inspect chunking for this document. The missing paragraph may have been split into the next chunk.",
        }
    if continuations:
        first = continuations[0]
        return {
            "stage": "llm_generate",
            "reason": (
                f"Evidence {first['evidence_id']} continues after the quoted passage, and that leftover "
                "text still overlaps the question. Generation may have stopped after one paragraph."
            ),
            "fix_hint": "Compare the quoted passage with Unused evidence for the same evidence ID.",
        }
    if same_doc_dropped:
        first = same_doc_dropped[0]
        return {
            "stage": first["lost_at"],
            "reason": (
                "A related chunk from the same document was retrieved and then dropped at "
                f"{first['lost_at']}: page {first['page']}."
            ),
            "fix_hint": first["fix_hint"],
        }
    if adjacent_neighbors:
        first = adjacent_neighbors[0]
        return {
            "stage": first["likely_stage"],
            "reason": (
                "The next chunk of the quoted document was not selected: "
                f"{first['document_id']} page {first['page']}."
            ),
            "fix_hint": first["fix_hint"],
        }
    return {
        "stage": "none",
        "reason": (
            "No automatic coverage gap was confirmed. If the real answer is longer than the returned "
            "answer, inspect Unused evidence, Neighbor chunks, and Dropped candidates in that order."
        ),
        "fix_hint": "Start with Unused evidence. If the missing paragraph is not there, check Neighbor chunks, then Dropped candidates.",
    }


def _neighbor_chunks(
    evidence: list[dict[str, Any]],
    chunks: dict[str, dict[str, Any]],
    query_tokens: set[str],
) -> list[dict[str, Any]]:
    evidence_ids = {item["chunk_id"] for item in evidence}
    wanted_docs = {item["document_id"] for item in evidence}
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks.values():
        if chunk["document_id"] in wanted_docs:
            by_doc.setdefault(chunk["document_id"], []).append(chunk)

    neighbors = []
    seen = set()
    for item in evidence:
        doc_chunks = by_doc.get(item["document_id"], [])
        current = chunks.get(item["chunk_id"], item)
        for chunk in doc_chunks:
            if chunk["chunk_id"] in evidence_ids or chunk["chunk_id"] in seen:
                continue
            same_block = chunk.get("block_id") and chunk.get("block_id") == current.get("block_id")
            piece_gap = abs(int(chunk.get("piece_index") or 0) - int(current.get("piece_index") or 0))
            page_gap = abs(int(chunk.get("page") or 0) - int(current.get("page") or 0))
            overlap = len(query_tokens & _tokens(chunk.get("text") or ""))
            adjacent_piece = same_block and piece_gap == 1
            nearby_related = page_gap <= 1 and overlap > 0
            if not adjacent_piece and not nearby_related:
                continue
            seen.add(chunk["chunk_id"])
            likely_stage = "chunk" if adjacent_piece or _boundary_flags(item["text"]).get("ends_mid_sentence") else "hybrid_search"
            neighbors.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "document_id": chunk["document_id"],
                    "page": chunk["page"],
                    "clause": chunk.get("clause"),
                    "piece_index": chunk.get("piece_index"),
                    "query_overlap": overlap,
                    "adjacent_piece": adjacent_piece,
                    "likely_stage": likely_stage,
                    "fix_hint": (
                        "The next piece of the same block was not used. Check chunking and whether retrieval kept that neighbor."
                        if adjacent_piece
                        else "A nearby page/clause chunk was not used. Check embedding search and hybrid retrieval."
                    ),
                    "text": chunk.get("text") or "",
                }
            )
    neighbors.sort(key=lambda row: (-row["query_overlap"], row["document_id"], row["page"] or 0))
    return neighbors[:12]


def _dropped_candidates(
    dense: list[dict[str, Any]],
    sparse: list[dict[str, Any]],
    fused: list[dict[str, Any]],
    ranked: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    chunks: dict[str, dict[str, Any]],
    query_tokens: set[str],
) -> list[dict[str, Any]]:
    evidence_ids = {item["chunk_id"] for item in evidence}
    fused_ids = {item["chunk_id"] for item in fused}
    ranked_top_ids = {item["chunk_id"] for item in ranked[: max(len(evidence), 1)]}
    retrieved_ids = {item["chunk_id"] for item in dense} | {item["chunk_id"] for item in sparse}
    dropped = []
    for chunk_id in retrieved_ids:
        if chunk_id in evidence_ids:
            continue
        chunk = chunks.get(chunk_id) or {}
        text = chunk.get("text") or ""
        overlap = len(query_tokens & _tokens(text))
        if chunk_id not in fused_ids:
            lost_at = "rrf"
            fix_hint = "This chunk was in dense or sparse top hits but missing after RRF. Change fusion or keep more candidates."
        elif chunk_id not in ranked_top_ids:
            lost_at = "rerank"
            fix_hint = "This chunk survived RRF but reranking pushed it below the evidence cut. Change reranking or evidence size."
        else:
            lost_at = "evidence_select"
            fix_hint = "This chunk survived rerank but evidence selection skipped it. Change duplicate filtering or the 4-10 evidence limit."
        dropped.append(
            {
                "chunk_id": chunk_id,
                "document_id": chunk.get("document_id"),
                "page": chunk.get("page"),
                "clause": chunk.get("clause"),
                "query_overlap": overlap,
                "lost_at": lost_at,
                "fix_hint": fix_hint,
                "preview": text[:220],
            }
        )
    dropped.sort(key=lambda row: (-row["query_overlap"], row["lost_at"], row["chunk_id"]))
    return dropped[:15]


def _render_report(
    *,
    question: str,
    answer: str,
    claims: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    dense: list[dict[str, Any]],
    sparse: list[dict[str, Any]],
    fused: list[dict[str, Any]],
    ranked: list[dict[str, Any]],
    chunks: dict[str, dict[str, Any]],
    generated: dict[str, Any],
    checked: dict[str, Any],
    diagnosis: dict[str, Any],
    trace: Trace,
) -> str:
    lines = [
        f"# Query debug report `{trace.trace_id}`",
        "",
        "Open this file after a question. Start at **Likely cause**. The first stage that lost the missing paragraph is the stage to fix.",
        "",
        "## Question",
        "",
        question,
        "",
        "## Answer shown to the user",
        "",
        answer,
        "",
        "## Likely cause",
        "",
        f"- Stage: `{diagnosis['likely_stage']}`",
        f"- Reason: {diagnosis['likely_reason']}",
        f"- Fix hint: {diagnosis['fix_hint']}",
        "",
        "## How to read an incomplete answer",
        "",
        "If the real answer is two paragraphs and the system returned one:",
        "",
        "1. Check **Unused evidence**. If the second paragraph is already in the selected evidence, generation dropped it.",
        "2. Check **Neighbor chunks**. If the second paragraph is in the next chunk of the same document, chunking or search dropped it.",
        "3. Check **Dropped candidates**. If that chunk was retrieved and later removed, the loss happened at RRF, rerank, or evidence selection.",
        "4. Check **Query embedding** and **Hybrid search**. If the needed chunk never appears, the bug is earlier than the LLM.",
        "",
        "## Stage status",
        "",
    ]
    for stage in trace.stages:
        lines.append(f"- `{stage['stage']}` · {stage['status']} · {stage['summary']}")
    if trace.problem:
        lines.extend(
            [
                "",
                f"First WARN/FAIL: `{trace.problem['stage']}` ({trace.problem['status']}) — {trace.problem['summary']}",
            ]
        )

    lines.extend(["", "## Query embedding", ""])
    embed_stage = _stage(trace, "query_embed")
    if embed_stage:
        details = embed_stage.get("details") or {}
        lines.append(f"- Model: {details.get('model')}")
        lines.append(f"- Dimension: {details.get('dimension')}")
        lines.append(f"- Status: {embed_stage.get('status')}")
    else:
        lines.append("- Query embedding stage was not recorded.")

    lines.extend(["", "## Hybrid search", "", "### Dense hits", ""])
    lines.extend(_hit_lines(dense, chunks))
    lines.extend(["", "### Sparse hits", ""])
    lines.extend(_hit_lines(sparse, chunks))

    lines.extend(["", "## RRF fusion", ""])
    for item in fused:
        chunk = chunks.get(item["chunk_id"], {})
        lines.append(
            f"- RRF {item.get('rrf_rank')} · {chunk.get('document_id')} · page {chunk.get('page')} · "
            f"clause {chunk.get('clause') or 'n/a'} · `{item['chunk_id']}`"
        )
        lines.append(f"  {(chunk.get('text') or '')[:240]}")

    lines.extend(["", "## Rerank", ""])
    for index, item in enumerate(ranked, start=1):
        chunk = chunks.get(item["chunk_id"], {})
        lines.append(
            f"- Rank {index} · score {item.get('rerank_score')} · RRF {item.get('rrf_rank')} · "
            f"{chunk.get('document_id')} · page {chunk.get('page')} · `{item['chunk_id']}`"
        )
        lines.append(f"  {(chunk.get('text') or '')[:240]}")

    lines.extend(["", "## Selected evidence", ""])
    for item in evidence:
        lines.append(
            f"### {item['evidence_id']} · {item['document_id']} · page {item['page']} · "
            f"clause {item.get('clause') or 'n/a'}"
        )
        lines.append("")
        lines.append(item["text"])
        lines.append("")

    lines.extend(
        [
            "## Generation",
            "",
            f"- Model: {generated.get('model')}",
            f"- Mode: {generated.get('mode')}",
            f"- Quotes used: {len(claims)}",
            "",
        ]
    )
    raw = ""
    gen_stage = _stage(trace, "llm_generate")
    if gen_stage:
        raw = (gen_stage.get("details") or {}).get("raw_output") or (gen_stage.get("details") or {}).get("raw_preview") or ""
    lines.extend(["Raw model output:", "", "```", raw or "(empty)", "```", ""])
    if claims:
        lines.append("Quoted passages:")
        lines.append("")
        for claim in claims:
            lines.append(
                f"- {claim.get('evidence_id')} · {claim.get('document_id')} · page {claim.get('page')}"
            )
            lines.append(f"  {claim.get('quote')}")
    else:
        lines.append("No grounded quotes were used.")

    lines.extend(["", "## Citation check", ""])
    lines.append(f"- Unsupported quotes: {checked.get('unsupported_citations') or []}")

    lines.extend(["", "## Unused evidence", ""])
    if diagnosis["unused_evidence"]:
        for item in diagnosis["unused_evidence"]:
            lines.append(
                f"### {item['evidence_id']} · {item['document_id']} · page {item['page']}"
            )
            for row in item["unused_sentences"]:
                mark = "question overlap" if row["query_overlap"] else "no question overlap"
                lines.append(f"- ({mark}, overlap {row['query_overlap']}) {row['sentence']}")
            lines.append("")
    else:
        lines.append("Every selected evidence sentence was used, or the answer had no leftover sentences.")

    lines.extend(["", "## Neighbor chunks not used in the answer", ""])
    if diagnosis["neighbor_chunks"]:
        for item in diagnosis["neighbor_chunks"]:
            lines.append(
                f"- overlap {item['query_overlap']} · {item['document_id']} · page {item['page']} · "
                f"clause {item.get('clause') or 'n/a'} · likely `{item['likely_stage']}` · `{item['chunk_id']}`"
            )
            lines.append(item["text"])
            lines.append("")
    else:
        lines.append("No unused neighboring chunks were found for the selected documents.")

    lines.extend(["", "## Dropped candidates", ""])
    if diagnosis["dropped_candidates"]:
        for item in diagnosis["dropped_candidates"]:
            lines.append(
                f"- lost at `{item['lost_at']}` · overlap {item['query_overlap']} · "
                f"{item['document_id']} · page {item['page']} · `{item['chunk_id']}`"
            )
            lines.append(f"  {item['preview']}")
    else:
        lines.append("No retrieved candidate was dropped before evidence selection.")

    lines.extend(["", "## Chunk boundary issues", ""])
    if diagnosis["chunk_boundary_issues"]:
        for item in diagnosis["chunk_boundary_issues"]:
            flags = []
            if item.get("starts_mid_sentence"):
                flags.append("starts mid-sentence")
            if item.get("ends_mid_sentence"):
                flags.append("ends mid-sentence")
            lines.append(
                f"- {item['evidence_id']} · {item['document_id']} · page {item['page']} · {', '.join(flags)}"
            )
            lines.append(f"  {item['preview']}")
    else:
        lines.append("Selected evidence chunks do not look split mid-sentence.")

    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- This report: `data/debug/{trace.trace_id}.md`",
            "- Latest report: `data/debug/latest.md`",
            f"- Full JSON trace: `data/traces/{trace.trace_id}.json`",
            "",
        ]
    )
    return "\n".join(lines)


def _hit_lines(hits: list[dict[str, Any]], chunks: dict[str, dict[str, Any]]) -> list[str]:
    if not hits:
        return ["- None"]
    lines = []
    for item in hits:
        chunk = chunks.get(item["chunk_id"], {})
        lines.append(
            f"- Rank {item.get('rank')} · score {item.get('score')} · {item.get('document_id')} · "
            f"page {item.get('page')} · clause {item.get('clause') or 'n/a'} · `{item.get('chunk_id')}`"
        )
        lines.append(f"  {(chunk.get('text') or item.get('preview') or '')[:240]}")
    return lines


def _stage(trace: Trace, name: str) -> dict[str, Any] | None:
    for stage in trace.stages:
        if stage["stage"] == name:
            return stage
    return None


def _boundary_flags(text: str) -> dict[str, bool]:
    stripped = (text or "").strip()
    if not stripped:
        return {"starts_mid_sentence": False, "ends_mid_sentence": False}
    starts = stripped[0].islower()
    ends = stripped[-1] not in ".!?:;\"”'"
    return {"starts_mid_sentence": starts, "ends_mid_sentence": ends}


def _sentences(text: str) -> list[str]:
    parts = [part.strip(" -\t") for part in SENTENCE_RE.split(text) if part.strip()]
    return parts or [text.strip()]


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token not in STOPWORDS and len(token) > 2}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _text_after_quote(text: str, quote: str) -> str:
    normalized_text = _normalize(text)
    normalized_quote = _normalize(quote)
    if not normalized_quote:
        return ""
    index = normalized_text.find(normalized_quote)
    if index < 0:
        return ""
    return normalized_text[index + len(normalized_quote) :].strip()
