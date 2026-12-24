from __future__ import annotations

import json
import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.backend.config import DEBUG_DIR, TRACE_DIR


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Trace:
    """Collects stage-by-stage evidence so a bad answer can be tied to one pipeline."""

    def __init__(self, kind: str, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or new_id(kind)
        self.kind = kind
        self.started_at = utc_now()
        self.stages: list[dict[str, Any]] = []
        self.problem: dict[str, Any] | None = None
        self.meta: dict[str, Any] = {}
        self.debug_files: dict[str, str] = {}

    def add_stage(
        self,
        name: str,
        status: str,
        *,
        summary: str,
        details: dict[str, Any] | None = None,
        duration_ms: int = 0,
        error: str | None = None,
        fix_hint: str | None = None,
    ) -> dict[str, Any]:
        stage = {
            "stage": name,
            "status": status,
            "summary": summary,
            "duration_ms": duration_ms,
            "details": details or {},
            "error": error,
            "fix_hint": fix_hint,
        }
        self.stages.append(stage)
        if status in {"FAIL", "WARN"} and self.problem is None:
            self.problem = {
                "stage": name,
                "status": status,
                "summary": summary,
                "error": error,
                "fix_hint": fix_hint
                or f"Inspect the {name} stage output before changing later stages.",
            }
        return stage

    @contextmanager
    def span(self, name: str, fix_hint: str) -> Iterator[dict[str, Any]]:
        started = time.perf_counter()
        payload: dict[str, Any] = {"details": {}, "summary": "", "status": "OK"}
        try:
            yield payload
            duration_ms = int((time.perf_counter() - started) * 1000)
            self.add_stage(
                name,
                payload.get("status", "OK"),
                summary=payload.get("summary") or f"{name} completed",
                details=payload.get("details") or {},
                duration_ms=duration_ms,
                error=payload.get("error"),
                fix_hint=payload.get("fix_hint") or (fix_hint if payload.get("status") != "OK" else None),
            )
        except Exception as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            self.add_stage(
                name,
                "FAIL",
                summary=f"{name} failed",
                details={"traceback": traceback.format_exc()},
                duration_ms=duration_ms,
                error=str(exc),
                fix_hint=fix_hint,
            )
            raise

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "kind": self.kind,
            "started_at": self.started_at,
            "finished_at": utc_now(),
            "problem": self.problem,
            "meta": self.meta,
            "debug_files": self.debug_files,
            "stages": self.stages,
        }

    def save(self) -> Path:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACE_DIR / f"{self.trace_id}.json"
        self.debug_files["trace_json"] = str(path)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def save_report(self, markdown: str) -> Path:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        report_path = DEBUG_DIR / f"{self.trace_id}.md"
        latest_path = DEBUG_DIR / "latest.md"
        report_path.write_text(markdown, encoding="utf-8")
        latest_path.write_text(markdown, encoding="utf-8")
        self.debug_files["report_md"] = str(report_path)
        self.debug_files["latest_md"] = str(latest_path)
        return report_path
