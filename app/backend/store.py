from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from rank_bm25 import BM25Okapi

from app.backend.config import INDEX_DIR, QDRANT_DIR
from app.backend.debug import Trace

_client: QdrantClient | None = None
_chunk_cache: dict[str, list[dict[str, Any]]] = {}
_bm25_cache: dict[str, tuple[BM25Okapi, list[str]]] = {}


def client() -> QdrantClient:
    global _client
    if _client is None:
        QDRANT_DIR.mkdir(parents=True, exist_ok=True)
        _client = QdrantClient(path=str(QDRANT_DIR))
    return _client


def reset_client() -> None:
    global _client
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
        _client = None


def collection_name(collection_id: str) -> str:
    return f"rag_{collection_id}"


def publish_index(
    collection_id: str,
    chunks: list[dict[str, Any]],
    vectors: np.ndarray,
    trace: Trace,
) -> dict[str, Any]:
    with trace.span(
        "index_publish",
        "Check Qdrant point count, BM25 corpus size, and stored metadata. A publish mismatch is an index bug, not an LLM bug.",
    ) as stage:
        qdrant = client()
        name = collection_name(collection_id)
        dim = int(vectors.shape[1])
        if qdrant.collection_exists(name):
            current = qdrant.get_collection(name)
            current_dim = current.config.params.vectors.size
            if current_dim != dim:
                qdrant.delete_collection(name)
                reset_client()
                qdrant = client()
            else:
                qdrant.delete_collection(name)
        qdrant.create_collection(
            collection_name=name,
            vectors_config=qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
        )

        points = []
        for idx, chunk in enumerate(chunks):
            points.append(
                qmodels.PointStruct(
                    id=idx + 1,
                    vector=vectors[idx].tolist(),
                    payload=chunk,
                )
            )
        qdrant.upsert(collection_name=name, points=points, wait=True)

        tokenized = [c["retrieval_text"].lower().split() for c in chunks]
        bm25 = BM25Okapi(tokenized)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        meta_path = INDEX_DIR / f"{collection_id}.meta.json"
        bm25_path = INDEX_DIR / f"{collection_id}.bm25.pkl"
        chunks_path = INDEX_DIR / f"{collection_id}.chunks.json"
        meta = {
            "collection_id": collection_id,
            "chunk_count": len(chunks),
            "vector_dim": dim,
            "qdrant_collection": name,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        chunks_path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
        with bm25_path.open("wb") as handle:
            pickle.dump({"bm25": bm25, "chunk_ids": [c["chunk_id"] for c in chunks]}, handle)

        info = qdrant.get_collection(name)
        stage["details"] = {
            "qdrant_collection": name,
            "points": info.points_count,
            "vector_dim": dim,
            "bm25_docs": len(tokenized),
            "meta_path": str(meta_path),
        }
        if info.points_count != len(chunks):
            stage["status"] = "FAIL"
            stage["summary"] = "Qdrant point count does not match chunk count"
            raise RuntimeError(stage["summary"])
        stage["summary"] = f"Published {len(chunks)} chunks for {collection_id}"
        _chunk_cache.pop(collection_id, None)
        _bm25_cache.pop(collection_id, None)
        return meta


def load_chunks(collection_id: str) -> list[dict[str, Any]]:
    cached = _chunk_cache.get(collection_id)
    if cached is not None:
        return cached
    path = INDEX_DIR / f"{collection_id}.chunks.json"
    if not path.exists():
        raise FileNotFoundError(f"No index for {collection_id}. Run ingest first.")
    chunks = json.loads(path.read_text(encoding="utf-8"))
    _chunk_cache[collection_id] = chunks
    return chunks


def load_bm25(collection_id: str) -> tuple[BM25Okapi, list[str]]:
    cached = _bm25_cache.get(collection_id)
    if cached is not None:
        return cached
    path = INDEX_DIR / f"{collection_id}.bm25.pkl"
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    loaded = (payload["bm25"], payload["chunk_ids"])
    _bm25_cache[collection_id] = loaded
    return loaded


def preload_indexes(collection_ids: list[str]) -> None:
    for collection_id in collection_ids:
        if index_ready(collection_id):
            load_chunks(collection_id)
            load_bm25(collection_id)


def index_ready(collection_id: str) -> bool:
    return (INDEX_DIR / f"{collection_id}.chunks.json").exists() and (
        INDEX_DIR / f"{collection_id}.meta.json"
    ).exists()
