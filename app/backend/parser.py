from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import fitz

from app.backend.config import PARSED_DIR
from app.backend.debug import Trace

CLAUSE_RE = re.compile(
    r"^(?P<clause>(?:\d+\.)+\d+|\d+\.\d+|§?\d+(?:\.\d+)*)\b(?P<title>\s+.+)?$"
)
HEADING_RE = re.compile(r"^(?P<title>[A-Z][A-Za-z0-9 /,&()'%-]{3,80})$")


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf(record: dict[str, Any], trace: Trace) -> dict[str, Any]:
    path = Path(record["path"])
    with trace.span(
        "parse",
        "Inspect parser output for this document. If a clause is missing here, later retrieval cannot recover it.",
    ) as stage:
        pages: list[dict[str, Any]] = []
        empty_pages: list[int] = []
        blocks: list[dict[str, Any]] = []
        table_pages: list[int] = []

        with fitz.open(path) as doc:
            page_count = doc.page_count
            for page_number, page in enumerate(doc, start=1):
                raw = page.get_text("text") or ""
                text = _clean(raw)
                tables = []
                try:
                    found = page.find_tables()
                    for table_index, table in enumerate(found.tables if found else []):
                        extracted = table.extract() or []
                        rows = [
                            [("" if cell is None else str(cell)).strip() for cell in row]
                            for row in extracted
                        ]
                        if rows:
                            tables.append({"table_index": table_index, "rows": rows})
                except Exception as exc:  # table finder is optional
                    tables = []
                    stage.setdefault("details", {})
                    # keep going; prose text is still usable
                    _ = exc

                if tables:
                    table_pages.append(page_number)
                if not text:
                    empty_pages.append(page_number)

                page_blocks = _blocks_from_page(record["document_id"], page_number, text, tables)
                blocks.extend(page_blocks)
                pages.append(
                    {
                        "page": page_number,
                        "char_count": len(text),
                        "block_count": len(page_blocks),
                        "table_count": len(tables),
                        "preview": text[:240],
                    }
                )

        parsed = {
            "document_id": record["document_id"],
            "collection_id": record["collection_id"],
            "filename": record["filename"],
            "sha256": record["sha256"],
            "page_count": page_count,
            "parser": "pymupdf",
            "parser_note": (
                "Architecture names Docling. This build uses PyMuPDF so page text can be "
                "extracted on this machine; page numbers remain physical PDF pages."
            ),
            "pages": pages,
            "blocks": blocks,
            "empty_pages": empty_pages,
            "table_pages": table_pages,
        }

        PARSED_DIR.mkdir(parents=True, exist_ok=True)
        out = PARSED_DIR / record["collection_id"] / f"{record['document_id']}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")

        stage["details"] = {
            "document_id": record["document_id"],
            "page_count": page_count,
            "block_count": len(blocks),
            "empty_pages": empty_pages,
            "table_pages": table_pages,
            "parsed_path": str(out),
            "first_blocks": [
                {
                    "page": b["page"],
                    "clause": b.get("clause"),
                    "type": b["type"],
                    "preview": b["text"][:160],
                }
                for b in blocks[:6]
            ],
        }
        if page_count == 0 or not blocks:
            stage["status"] = "FAIL"
            stage["summary"] = f"Parser extracted no usable text from {record['filename']}"
            stage["fix_hint"] = "Open the PDF and check whether it is scanned or empty. OCR is out of scope."
            raise ValueError(stage["summary"])
        if empty_pages:
            stage["status"] = "WARN"
            stage["summary"] = (
                f"Parsed {record['filename']}: {page_count} pages, {len(blocks)} blocks, "
                f"{len(empty_pages)} empty pages"
            )
            stage["fix_hint"] = "Check empty pages in the parser output before blaming retrieval."
        else:
            stage["summary"] = f"Parsed {record['filename']}: {page_count} pages, {len(blocks)} blocks"
        return parsed


def _blocks_from_page(
    document_id: str,
    page: int,
    text: str,
    tables: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    ordinal = 0
    current_clause = None
    current_heading = None
    buffer: list[str] = []

    def flush(block_type: str = "prose") -> None:
        nonlocal ordinal, buffer
        joined = _clean("\n".join(buffer))
        buffer = []
        if not joined:
            return
        blocks.append(
            {
                "block_id": f"{document_id}/p{page}/b{ordinal:03d}",
                "page": page,
                "ordinal": ordinal,
                "type": block_type,
                "clause": current_clause,
                "heading": current_heading,
                "text": joined,
            }
        )
        ordinal += 1

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            if buffer:
                flush()
            continue
        clause_match = CLAUSE_RE.match(stripped)
        heading_match = HEADING_RE.match(stripped)
        if clause_match:
            flush()
            current_clause = clause_match.group("clause").lstrip("§")
            current_heading = stripped
            buffer.append(stripped)
            continue
        if heading_match and len(stripped.split()) <= 12:
            flush()
            current_heading = stripped
            buffer.append(stripped)
            continue
        buffer.append(stripped)
    flush()

    for table in tables:
        row_lines = []
        for row_index, row in enumerate(table["rows"]):
            cells = [cell for cell in row if cell]
            if not cells:
                continue
            row_lines.append(f"Row {row_index + 1}: " + " | ".join(cells))
        table_text = _clean("\n".join(row_lines))
        if not table_text:
            continue
        blocks.append(
            {
                "block_id": f"{document_id}/p{page}/t{table['table_index']:02d}",
                "page": page,
                "ordinal": ordinal,
                "type": "table",
                "clause": current_clause,
                "heading": current_heading,
                "text": table_text,
            }
        )
        ordinal += 1
    return blocks
