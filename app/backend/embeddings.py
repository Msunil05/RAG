from __future__ import annotations

import gc
from typing import Any

import numpy as np

from app.backend.config import (
    ARCHITECTURE_RERANK_MODEL,
    EMBED_MODEL,
    FALLBACK_EMBED_MODEL,
    FALLBACK_RERANK_MODEL,
    RERANK_MODEL,
)
from app.backend.debug import Trace

_embedder = None
_embedder_name = None
_reranker = None
_reranker_name = None


def _free() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def unload_models() -> None:
    global _embedder, _embedder_name, _reranker, _reranker_name
    _embedder = None
    _embedder_name = None
    _reranker = None
    _reranker_name = None
    _free()


def load_embedder(trace: Trace | None = None) -> tuple[Any, str]:
    global _embedder, _embedder_name
    if _embedder is not None:
        return _embedder, _embedder_name

    errors = []
    for name in (EMBED_MODEL, FALLBACK_EMBED_MODEL):
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(name, device="cpu")
            _embedder = model
            _embedder_name = name
            if trace is not None and name != EMBED_MODEL:
                trace.add_stage(
                    "embed_model",
                    "WARN",
                    summary=f"BGE-M3 could not be loaded; using fallback {name}",
                    details={"errors": errors, "model": name},
                    fix_hint="Install/load BAAI/bge-m3 if you need architecture-faithful embeddings.",
                )
            return _embedder, _embedder_name
        except Exception as exc:
            errors.append({"model": name, "error": str(exc)})
            _free()
    raise RuntimeError(f"No embedding model could be loaded: {errors}")


def embed_texts(texts: list[str], trace: Trace, stage_name: str = "embed") -> np.ndarray:
    with trace.span(
        stage_name,
        "Check embedding model load, vector dimension, and NaN values. Do not debug retrieval until this stage is OK.",
    ) as stage:
        model, name = load_embedder(trace)
        vectors = model.encode(
            texts,
            batch_size=8,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        norms = np.linalg.norm(vectors, axis=1)
        bad = int(np.isnan(vectors).any() or np.isinf(vectors).any() or np.any(norms == 0))
        stage["details"] = {
            "model": name,
            "architecture_target": EMBED_MODEL,
            "count": len(texts),
            "dimension": int(vectors.shape[1]),
            "dense_only_note": (
                "Architecture asks for BGE-M3 dense+sparse. Dense vectors come from the loaded "
                "embedding model; sparse/lexical ranking is a BM25 index over the same chunk text."
            ),
            "min_norm": float(norms.min()) if len(norms) else 0.0,
            "max_norm": float(norms.max()) if len(norms) else 0.0,
        }
        if bad:
            stage["status"] = "FAIL"
            stage["summary"] = "Embedding produced invalid vectors"
            raise ValueError(stage["summary"])
        if name != EMBED_MODEL:
            stage["status"] = "WARN"
            stage["summary"] = f"Embedded {len(texts)} texts with fallback model {name}"
        else:
            stage["summary"] = f"Embedded {len(texts)} texts with {name}"
        return vectors


def _is_large_reranker(name: str) -> bool:
    return "bge-reranker" in name.lower()


def load_reranker(trace: Trace | None = None) -> tuple[Any, str]:
    global _reranker, _reranker_name, _embedder, _embedder_name
    if _reranker is not None:
        return _reranker, _reranker_name

    errors = []
    for name in (RERANK_MODEL, FALLBACK_RERANK_MODEL):
        try:
            from sentence_transformers import CrossEncoder

            # The large reranker cannot sit in memory with BGE-M3 on this machine.
            if _is_large_reranker(name):
                _embedder = None
                _embedder_name = None
                _free()

            model = CrossEncoder(name, device="cpu")
            _reranker = model
            _reranker_name = name
            if trace is not None and name != RERANK_MODEL:
                trace.add_stage(
                    "rerank_model",
                    "WARN",
                    summary=f"{RERANK_MODEL} could not be loaded; using fallback {name}",
                    details={"errors": errors, "model": name},
                    fix_hint="Keep the small reranker available for fast CPU answers.",
                )
            return _reranker, _reranker_name
        except Exception as exc:
            errors.append({"model": name, "error": str(exc)})
            _free()
    raise RuntimeError(f"No reranker could be loaded: {errors}")


def preload_query_models() -> None:
    load_embedder()
    load_reranker()


def rerank_pairs(query: str, passages: list[str], trace: Trace) -> list[float]:
    with trace.span(
        "rerank",
        "Compare rerank order with RRF order. If the right chunk was in the top 25 but dropped here, change reranking.",
    ) as stage:
        if not passages:
            stage["summary"] = "No candidates to rerank"
            stage["details"] = {"count": 0}
            return []
        model, name = load_reranker(trace)
        pairs = [[query, passage] for passage in passages]
        batch_size = 4 if _is_large_reranker(name) else 16
        scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        values = [float(s) for s in np.asarray(scores).reshape(-1)]
        if any(np.isnan(values)):
            stage["status"] = "FAIL"
            stage["summary"] = "Reranker returned NaN scores"
            raise ValueError(stage["summary"])
        stage["details"] = {
            "model": name,
            "architecture_target": ARCHITECTURE_RERANK_MODEL,
            "pair_count": len(pairs),
            "score_preview": values[:8],
        }
        if name != RERANK_MODEL:
            stage["status"] = "WARN"
            stage["summary"] = f"Reranked {len(pairs)} candidates with fallback {name}"
        else:
            stage["summary"] = f"Reranked {len(pairs)} candidates with {name}"
        return values
