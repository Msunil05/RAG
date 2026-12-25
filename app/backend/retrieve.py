from __future__ import annotations

from typing import Any

import numpy as np

from app.backend.config import COLLECTIONS, DENSE_TOP_K, EVIDENCE_MAX, EVIDENCE_MIN, RRF_K, RRF_TOP_K, SPARSE_TOP_K
from app.backend.debug import Trace
from app.backend.embeddings import embed_texts, rerank_pairs
from app.backend.store import client, collection_name, index_ready, load_bm25, load_chunks


def warmup_retrieval() -> None:
    ready = [collection_id for collection_id in COLLECTIONS if index_ready(collection_id)]
    if not ready:
        return
    trace = Trace("warmup")
    query = "policy"
    query_vec = embed_texts([query], trace, stage_name="warmup_embed")[0]
    for collection_id in ready:
        load_chunks(collection_id)
        client().search(
            collection_name=collection_name(collection_id),
            query_vector=query_vec.tolist(),
            limit=1,
            with_payload=False,
        )
        bm25, _chunk_ids = load_bm25(collection_id)
        bm25.get_scores(query.split())
    rerank_pairs(query, ["policy"], trace)


def hybrid_search(query: str, trace: Trace) -> dict[str, Any]:
    ready = [collection_id for collection_id in COLLECTIONS if index_ready(collection_id)]
    if not ready:
        raise FileNotFoundError("No ingested index found. Run ingest first.")

    by_id: dict[str, dict[str, Any]] = {}
    for collection_id in ready:
        for chunk in load_chunks(collection_id):
            by_id[chunk["chunk_id"]] = chunk

    query_vec = embed_texts([query], trace, stage_name="query_embed")[0]

    with trace.span(
        "hybrid_search",
        "If the needed clause is absent from both dense and sparse hits, the bug is search/index, not the LLM.",
    ) as stage:
        dense_pool = []
        sparse_pool = []
        for collection_id in ready:
            dense_hits = client().search(
                collection_name=collection_name(collection_id),
                query_vector=query_vec.tolist(),
                limit=DENSE_TOP_K,
                with_payload=True,
            )
            for hit in dense_hits:
                payload = hit.payload or {}
                dense_pool.append(
                    {
                        "chunk_id": payload.get("chunk_id"),
                        "score": float(hit.score),
                        "document_id": payload.get("document_id"),
                        "collection_id": payload.get("collection_id") or collection_id,
                        "page": payload.get("page"),
                        "clause": payload.get("clause"),
                        "preview": (payload.get("text") or "")[:240],
                    }
                )

            bm25, chunk_ids = load_bm25(collection_id)
            scores = bm25.get_scores(query.lower().split())
            order = np.argsort(scores)[::-1][:SPARSE_TOP_K]
            for idx in order:
                chunk = by_id[chunk_ids[int(idx)]]
                sparse_pool.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "score": float(scores[int(idx)]),
                        "document_id": chunk["document_id"],
                        "collection_id": chunk["collection_id"],
                        "page": chunk["page"],
                        "clause": chunk["clause"],
                        "preview": chunk["text"][:240],
                    }
                )

        dense = _rank_hits(dense_pool, DENSE_TOP_K)
        sparse = _rank_hits(sparse_pool, SPARSE_TOP_K)
        stage["details"] = {
            "collections_searched": ready,
            "dense_top": dense,
            "sparse_top": sparse,
            "dense_count": len(dense),
            "sparse_count": len(sparse),
        }
        if not dense and not sparse:
            stage["status"] = "FAIL"
            stage["summary"] = "Hybrid search returned no candidates"
            raise RuntimeError(stage["summary"])
        stage["summary"] = f"Dense {len(dense)} + sparse {len(sparse)} candidates"
        return {"dense": dense, "sparse": sparse, "chunks": by_id}


def _rank_hits(hits: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    ordered = sorted(hits, key=lambda item: (-item["score"], item["chunk_id"]))[:limit]
    ranked = []
    for rank, hit in enumerate(ordered, start=1):
        ranked.append({**hit, "rank": rank})
    return ranked


def rrf_merge(dense: list[dict[str, Any]], sparse: list[dict[str, Any]], trace: Trace) -> list[dict[str, Any]]:
    with trace.span(
        "rrf",
        "If a needed chunk was in dense or sparse top-20 but missing after fusion, change RRF merge.",
    ) as stage:
        scores: dict[str, float] = {}
        best_rank: dict[str, int] = {}
        sources: dict[str, dict[str, Any]] = {}
        for hits in (dense, sparse):
            for hit in hits:
                chunk_id = hit["chunk_id"]
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + hit["rank"])
                best_rank[chunk_id] = min(best_rank.get(chunk_id, 999), hit["rank"])
                sources.setdefault(chunk_id, {"dense": None, "sparse": None})
        for hit in dense:
            sources[hit["chunk_id"]]["dense"] = {"rank": hit["rank"], "score": hit["score"]}
        for hit in sparse:
            sources[hit["chunk_id"]]["sparse"] = {"rank": hit["rank"], "score": hit["score"]}

        merged = sorted(scores, key=lambda cid: (-scores[cid], best_rank[cid], cid))[:RRF_TOP_K]
        fused = []
        for rank, chunk_id in enumerate(merged, start=1):
            fused.append(
                {
                    "chunk_id": chunk_id,
                    "rrf_rank": rank,
                    "rrf_score": scores[chunk_id],
                    "dense": sources[chunk_id]["dense"],
                    "sparse": sources[chunk_id]["sparse"],
                }
            )
        stage["details"] = {"fused_top": fused, "fused_count": len(fused)}
        stage["summary"] = f"RRF kept {len(fused)} chunks"
        return fused


def rerank_candidates(
    query: str,
    fused: list[dict[str, Any]],
    chunks: dict[str, dict[str, Any]],
    trace: Trace,
) -> list[dict[str, Any]]:
    passages = [chunks[item["chunk_id"]]["retrieval_text"] for item in fused]
    scores = rerank_pairs(query, passages, trace)
    ranked = []
    for item, score in zip(fused, scores):
        ranked.append({**item, "rerank_score": score})
    ranked.sort(key=lambda x: (-x["rerank_score"], x["rrf_rank"], x["chunk_id"]))
    # annotate the already-recorded rerank stage with order
    if trace.stages and trace.stages[-1]["stage"] == "rerank":
        trace.stages[-1]["details"]["reranked_top"] = [
            {
                "chunk_id": item["chunk_id"],
                "rerank_score": item["rerank_score"],
                "rrf_rank": item["rrf_rank"],
                "document_id": chunks[item["chunk_id"]]["document_id"],
                "page": chunks[item["chunk_id"]]["page"],
                "clause": chunks[item["chunk_id"]]["clause"],
                "preview": chunks[item["chunk_id"]]["text"][:240],
            }
            for item in ranked
        ]
    return ranked


def select_evidence(
    ranked: list[dict[str, Any]],
    chunks: dict[str, dict[str, Any]],
    trace: Trace,
) -> list[dict[str, Any]]:
    with trace.span(
        "evidence_select",
        "If the right chunk survived rerank but is missing from the 4-10 evidence pack, change evidence selection.",
    ) as stage:
        selected = []
        seen_text = set()
        for item in ranked:
            chunk = chunks[item["chunk_id"]]
            key = (chunk["document_id"], chunk["page"], chunk["text"][:200])
            if key in seen_text:
                continue
            seen_text.add(key)
            evidence_id = f"E{len(selected) + 1}"
            selected.append(
                {
                    "evidence_id": evidence_id,
                    "chunk_id": chunk["chunk_id"],
                    "document_id": chunk["document_id"],
                    "filename": chunk["filename"],
                    "page": chunk["page"],
                    "clause": chunk["clause"],
                    "heading": chunk.get("heading"),
                    "block_id": chunk.get("block_id"),
                    "piece_index": chunk.get("piece_index"),
                    "text": chunk["text"],
                    "rerank_score": item.get("rerank_score"),
                    "rrf_rank": item.get("rrf_rank"),
                }
            )
            if len(selected) >= EVIDENCE_MAX:
                break
        stage["details"] = {
            "selected_count": len(selected),
            "target": f"{EVIDENCE_MIN}-{EVIDENCE_MAX}",
            "evidence": [
                {
                    "evidence_id": e["evidence_id"],
                    "document_id": e["document_id"],
                    "page": e["page"],
                    "clause": e["clause"],
                    "preview": e["text"][:240],
                    "text": e["text"],
                }
                for e in selected
            ],
        }
        if not selected:
            stage["status"] = "FAIL"
            stage["summary"] = "No evidence selected"
            raise RuntimeError(stage["summary"])
        if len(selected) < EVIDENCE_MIN:
            stage["status"] = "WARN"
            stage["summary"] = f"Only {len(selected)} evidence chunks available"
        else:
            stage["summary"] = f"Selected {len(selected)} evidence chunks"
        return selected
