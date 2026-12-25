# RAG Knowledge Assistant

Debug-first local RAG system for the DWP and Northbridge corpus.

Generation uses the Claude API. Keep the key in `.env` as `ANTHROPIC_API_KEY`. The key stays on the server and is never sent to the UI.

If the documents do not contain the answer, the UI shows `Information is not found`.

The documents stay indexed. The server loads the index and query models at startup so later questions do not rebuild the index.

## Paths

- Frontend: `app/frontend`
- Backend: `app/backend`
- Specification: `Document/RAG_PRODUCT_SPECIFICATION_V0.4.pdf`
- Corpus: `Document/corpus/DWP` and `Document/corpus/Northbridge`

## Setup

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.backend.ingest --collection northbridge
.\.venv\Scripts\python.exe -m app.backend.ingest --collection dwp
.\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000

## Debug

The UI has a Query section and a Generate answer section. The answer section shows only the answer. Sources stay in the debug files.

Answers are copied from the documents. If the documents do not contain an accurate answer, the UI shows `Information is not found`.

Every query writes:
- a readable report at `data/debug/latest.md`
- the same report at `data/debug/<trace_id>.md`
- a full JSON trace at `data/traces/<trace_id>.json`

Open `data/debug/latest.md` after a question. Start at **Likely cause**.
If the real answer is two paragraphs and the system returned one, use the report to see whether the missing paragraph was lost at chunking, embedding/search, RRF, rerank, evidence selection, or generation.

Ingest still writes stage traces under `data/traces`.
