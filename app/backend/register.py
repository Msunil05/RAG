from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from app.backend.config import COLLECTIONS
from app.backend.debug import Trace


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def register_collection(collection_id: str, trace: Trace) -> list[dict[str, Any]]:
    if collection_id not in COLLECTIONS:
        raise ValueError(f"Unknown collection: {collection_id}")

    folder: Path = COLLECTIONS[collection_id]["folder"]
    with trace.span(
        "register_validate",
        "Fix the corpus register: missing folder, unreadable PDF, or unexpected file count.",
    ) as stage:
        if not folder.exists():
            stage["status"] = "FAIL"
            stage["summary"] = f"Corpus folder missing: {folder}"
            stage["fix_hint"] = "Put the PDFs in Document/corpus/<collection> and rerun ingest."
            raise FileNotFoundError(stage["summary"])

        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
        records = []
        unreadable = []
        for path in files:
            header = path.read_bytes()[:5]
            readable = header == b"%PDF-"
            record = {
                "document_id": path.stem,
                "collection_id": collection_id,
                "filename": path.name,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "readable_pdf": readable,
            }
            records.append(record)
            if not readable:
                unreadable.append(path.name)

        expected_note = None
        if collection_id == "dwp" and len(records) != 63:
            expected_note = (
                f"DWP folder currently has {len(records)} PDFs. "
                "A 63-file DWP set was mentioned earlier; ingest uses the files actually on disk."
            )
        if collection_id == "northbridge" and len(records) != 6:
            expected_note = f"Northbridge folder currently has {len(records)} PDFs; expected 6."

        stage["details"] = {
            "collection_id": collection_id,
            "folder": str(folder),
            "file_count": len(records),
            "filenames": [r["filename"] for r in records],
            "unreadable": unreadable,
            "count_note": expected_note,
        }
        if unreadable:
            stage["status"] = "FAIL"
            stage["summary"] = f"{len(unreadable)} files are not readable PDFs"
            stage["fix_hint"] = "Replace corrupt files in the corpus folder, then re-ingest."
            raise ValueError(stage["summary"])
        if not records:
            stage["status"] = "FAIL"
            stage["summary"] = "No PDF files found"
            raise FileNotFoundError(stage["summary"])
        if expected_note:
            stage["status"] = "WARN"
            stage["summary"] = expected_note
            stage["fix_hint"] = "Confirm the frozen corpus count before treating retrieval gaps as search bugs."
        else:
            stage["summary"] = f"Registered {len(records)} PDFs for {collection_id}"
        return records
