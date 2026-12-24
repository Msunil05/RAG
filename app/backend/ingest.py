from __future__ import annotations

import argparse
import json
from typing import Any

from app.backend.chunker import attach_metadata, chunk_document
from app.backend.config import COLLECTIONS, DATA_DIR
from app.backend.debug import Trace, new_id
from app.backend.embeddings import embed_texts, unload_models
from app.backend.parser import parse_pdf
from app.backend.register import register_collection
from app.backend.store import publish_index


def ingest_collection(collection_id: str) -> dict[str, Any]:
    trace = Trace("ingest")
    generation_id = new_id("gen")
    try:
        return _ingest_collection(collection_id, trace, generation_id)
    except Exception:
        trace.save()
        raise


def _ingest_collection(collection_id: str, trace: Trace, generation_id: str) -> dict[str, Any]:
    records = register_collection(collection_id, trace)

    all_chunks: list[dict[str, Any]] = []
    doc_summaries = []
    for index, record in enumerate(records, start=1):
        print(f"[{index}/{len(records)}] parse/chunk {record['filename']}", flush=True)
        parsed = parse_pdf(record, trace)
        chunks = chunk_document(parsed, trace)
        chunks = attach_metadata(chunks, generation_id, trace)
        all_chunks.extend(chunks)
        doc_summaries.append(
            {
                "document_id": record["document_id"],
                "pages": parsed["page_count"],
                "blocks": len(parsed["blocks"]),
                "chunks": len(chunks),
            }
        )

    texts = [c["retrieval_text"] for c in all_chunks]
    print(f"Embedding {len(texts)} chunks...", flush=True)
    vectors = embed_texts(texts, trace, stage_name="embed_chunks")
    meta = publish_index(collection_id, all_chunks, vectors, trace)
    unload_models()

    report = {
        "generation_id": generation_id,
        "collection_id": collection_id,
        "documents": doc_summaries,
        "chunk_count": len(all_chunks),
        "index": meta,
        "problem": trace.problem,
        "trace": trace.to_dict(),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / f"ingest_{collection_id}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    trace.save()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a RAG collection with stage traces")
    parser.add_argument("--collection", choices=sorted(COLLECTIONS), required=True)
    args = parser.parse_args()
    report = ingest_collection(args.collection)
    print(json.dumps({k: report[k] for k in ("generation_id", "collection_id", "chunk_count", "problem")}, indent=2))
    print(f"Documents ingested: {len(report['documents'])}")


if __name__ == "__main__":
    main()
