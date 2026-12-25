import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT / ".env"


def load_env_file(path: Path = ENV_PATH) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ[key] = value


load_env_file()
DOCUMENT_ROOT = ROOT / "Document"
CORPUS_ROOT = DOCUMENT_ROOT / "corpus"
SPEC_PATH = DOCUMENT_ROOT / "RAG_PRODUCT_SPECIFICATION_V0.4.pdf"

DATA_DIR = ROOT / "data"
TRACE_DIR = DATA_DIR / "traces"
DEBUG_DIR = DATA_DIR / "debug"
INDEX_DIR = DATA_DIR / "index"
PARSED_DIR = DATA_DIR / "parsed"
QDRANT_DIR = DATA_DIR / "qdrant"

COLLECTIONS = {
    "dwp": {
        "folder": CORPUS_ROOT / "DWP",
        "label": "DWP public reference",
        "authority": "DWP public snapshot — not proof of contractual applicability",
    },
    "northbridge": {
        "folder": CORPUS_ROOT / "Northbridge",
        "label": "Northbridge simulation — draft policies",
        "authority": "Fictional draft — simulation only",
    },
}

# Documents stay indexed with BGE-M3. Query rerank uses the small CPU model
# because bge-reranker-v2-m3 takes about a minute on this 8 GB machine.
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FALLBACK_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
FALLBACK_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
ARCHITECTURE_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

PROSE_CHUNK_TOKENS = 512
TABLE_CHUNK_TOKENS = 1200
CHUNK_OVERLAP_TOKENS = 64
DENSE_TOP_K = 20
SPARSE_TOP_K = 20
RRF_TOP_K = 25
RRF_K = 60
EVIDENCE_MIN = 4
EVIDENCE_MAX = 10

CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_API_VERSION = "2023-06-01"
CLAUDE_KEY_NAMES = ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "API_KEY")


def claude_model() -> str:
    load_env_file()
    return (os.environ.get("CLAUDE_MODEL") or "claude-sonnet-5-6").strip()


def claude_api_key() -> str:
    load_env_file()
    for name in CLAUDE_KEY_NAMES:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


def redact_secret(text: str) -> str:
    key = claude_api_key()
    if key and key in (text or ""):
        return text.replace(key, "[redacted]")
    return text


HOST = "127.0.0.1"
PORT = 8000
