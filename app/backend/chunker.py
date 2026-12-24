from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from app.backend.config import CHUNK_OVERLAP_TOKENS, INDEX_DIR, PROSE_CHUNK_TOKENS, TABLE_CHUNK_TOKENS
from app.backend.debug import Trace

TOKEN_RE = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    # Conservative estimate used before the embedding tokenizer is loaded.
    words = TOKEN_RE.findall(text)
    return max(1, int(len(words) * 1.3))


def chunk_document(parsed: dict[str, Any], trace: Trace) -> list[dict[str, Any]]:
    with trace.span(
        "chunk",
        "Inspect chunk text and clause IDs. If the needed sentence was split away from its clause, change chunking.",
    ) as stage:
        chunks: list[dict[str, Any]] = []
        for block in parsed["blocks"]:
            limit = TABLE_CHUNK_TOKENS if block["type"] == "table" else PROSE_CHUNK_TOKENS
            pieces = _split_text(block["text"], limit, CHUNK_OVERLAP_TOKENS)
            for piece_index, piece in enumerate(pieces):
                retrieval_text = _retrieval_text(parsed, block, piece)
                chunk_id = _chunk_id(parsed, block, piece_index, retrieval_text)
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "collection_id": parsed["collection_id"],
                        "document_id": parsed["document_id"],
                        "filename": parsed["filename"],
                        "page": block["page"],
                        "clause": block.get("clause"),
                        "heading": block.get("heading"),
                        "content_type": block["type"],
                        "block_id": block["block_id"],
                        "piece_index": piece_index,
                        "text": piece,
                        "retrieval_text": retrieval_text,
                        "token_estimate": estimate_tokens(retrieval_text),
                        "text_sha256": hashlib.sha256(retrieval_text.encode("utf-8")).hexdigest(),
                    }
                )

        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        out = INDEX_DIR / parsed["collection_id"] / f"{parsed['document_id']}.chunks.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

        empty = [c["chunk_id"] for c in chunks if not c["text"].strip()]
        stage["details"] = {
            "document_id": parsed["document_id"],
            "chunk_count": len(chunks),
            "table_chunks": sum(1 for c in chunks if c["content_type"] == "table"),
            "max_tokens": max((c["token_estimate"] for c in chunks), default=0),
            "empty_chunks": empty,
            "sample": [
                {
                    "chunk_id": c["chunk_id"],
                    "page": c["page"],
                    "clause": c["clause"],
                    "tokens": c["token_estimate"],
                    "preview": c["text"][:140],
                }
                for c in chunks[:5]
            ],
            "chunk_path": str(out),
        }
        if not chunks or empty:
            stage["status"] = "FAIL"
            stage["summary"] = f"Chunking failed for {parsed['document_id']}"
            raise ValueError(stage["summary"])
        stage["summary"] = f"Created {len(chunks)} chunks for {parsed['document_id']}"
        return chunks


def attach_metadata(chunks: list[dict[str, Any]], generation_id: str, trace: Trace) -> list[dict[str, Any]]:
    with trace.span(
        "metadata",
        "Check document, page, and clause metadata. Wrong locators here produce wrong citations later.",
    ) as stage:
        missing = []
        for chunk in chunks:
            chunk["generation_id"] = generation_id
            chunk["citation"] = {
                "document_id": chunk["document_id"],
                "filename": chunk["filename"],
                "page": chunk["page"],
                "clause": chunk["clause"],
                "collection_id": chunk["collection_id"],
            }
            if not chunk["document_id"] or not chunk["page"]:
                missing.append(chunk["chunk_id"])
        stage["details"] = {
            "chunk_count": len(chunks),
            "missing_locator": missing,
            "sample_citation": chunks[0]["citation"] if chunks else None,
        }
        if missing:
            stage["status"] = "FAIL"
            stage["summary"] = "Some chunks are missing document/page metadata"
            raise ValueError(stage["summary"])
        stage["summary"] = f"Attached metadata to {len(chunks)} chunks"
        return chunks


def _retrieval_text(parsed: dict[str, Any], block: dict[str, Any], piece: str) -> str:
    parts = [
        parsed["document_id"],
        f"page {block['page']}",
    ]
    if block.get("clause"):
        parts.append(f"clause {block['clause']}")
    if block.get("heading"):
        parts.append(block["heading"])
    parts.append(piece)
    return "\n".join(parts)


def _chunk_id(parsed: dict[str, Any], block: dict[str, Any], piece_index: int, text: str) -> str:
    raw = f"{parsed['collection_id']}|{parsed['document_id']}|{parsed['sha256']}|{block['block_id']}|{piece_index}|{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _split_text(text: str, limit: int, overlap: int) -> list[str]:
    if estimate_tokens(text) <= limit:
        return [text]
    words = text.split()
    # Convert token budget back to a word window.
    window = max(40, int(limit / 1.3))
    step = max(20, window - max(8, int(overlap / 1.3)))
    pieces = []
    start = 0
    while start < len(words):
        piece = " ".join(words[start : start + window]).strip()
        if piece:
            pieces.append(piece)
        if start + window >= len(words):
            break
        start += step
    return pieces or [text]
