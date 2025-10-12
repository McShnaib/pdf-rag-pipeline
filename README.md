## RAGproductionAPP – Deep Technical Documentation and Line‑by‑Line Commentary

This document is a comprehensive, engineer‑level walkthrough of the application, its architecture, and the technical rationale behind key decisions. It includes line‑by‑line or section‑by‑section commentary for each source file, non‑code assets, configuration, and runtime commands.

---

## High‑Level Overview

- **Goal**: Provide a production‑leaning RAG (Retrieval‑Augmented Generation) pipeline for ingesting PDFs into a vector database (Qdrant) and answering user questions using retrieved context and a generative model (Google Gemini).
- **Architecture**: Event‑driven, with background functions orchestrated by Inngest; API surface via FastAPI; UI via Streamlit; embeddings and LLM via Google Generative AI; vector store via Qdrant.

### Data Flow
1. A PDF is uploaded from the Streamlit UI.
2. UI emits an event `rag/ingest_pdf` to the Inngest dev server.
3. Inngest function `Ingest PDF` runs: it chunks the PDF, embeds chunks with Gemini embeddings, and upserts vectors + payloads into Qdrant.
4. User submits a question in the Streamlit UI, emitting `rag/query_pdf_ai`.
5. Inngest function `Query PDF` embeds the question, searches Qdrant, builds a prompt from retrieved chunks, calls Gemini to generate an answer, and returns sources.
6. The UI polls Inngest for run output, then displays the answer and sources.

### Key Design Choices
- **Event‑driven orchestration (Inngest)**: Decouples UI from ingestion/query workloads; enables retries, steps, and observability.
- **Qdrant**: A fast, production‑ready vector database with cosine similarity, HNSW index, and a clean Python client.
- **Gemini for both embeddings and generation**: Reduces cross‑vendor complexity; ensures embedding dimensionality (768) matches vector store config.
- **PDF chunking with LlamaIndex’s `SentenceSplitter`**: Provides configurable chunk size/overlap, suitable defaults (1000/200) for retrieval relevance.
- **Deterministic UUIDv5 IDs**: Stable per `(source_id, chunk_index)` mapping; enables idempotent upserts and predictable storage.

---

## Setup and Prerequisites

- Python >= 3.12
- Docker (for local Qdrant)
- Inngest CLI for local dev
- Google API key(s) with access to Gemini (text‑embedding and generation)

Create a `.env` file (do not commit real secrets):

```env
GEMINI_API_KEY=your_gemini_api_key
GOOGLE_API_KEY=your_google_api_key
```

Install dependencies via `uv` (as implied by `pyproject.toml` and `uv.lock`):

```bash
uv pip install -r pyproject.toml
```

Run services (see `Commands.txt`):

```bash
uv run uvicorn main:app --reload
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
docker run -d -p 6333:6333 -v "${PWD}/qdrant_storage:/qdrant/storage" qdrant/qdrant
```

Run the Streamlit UI:

```bash
uv run streamlit run streamlit_app.py
```

---

## File‑by‑File Commentary and Rationale

### `pyproject.toml`
- `[project]` block defines project metadata and dependencies.
- `requires-python = ">=3.12"`: uses Python 3.12 for latest typing/perf improvements.
- Dependencies:
  - `dotenv`: environment variable management.
  - `fastapi`, `uvicorn`: API server and ASGI runtime.
  - `google-generativeai`: Gemini API for embedding and generation.
  - `inngest`: event orchestration and step‑based functions.
  - `llama-index-core`, `llama-index-readers-file`: chunking and PDF reading utilities.
  - `pydantic`: data validation for models used in events/results.
  - `qdrant-client`: vector DB client; handles collection mgmt and queries.
  - `streamlit`: lightweight UI for uploads and QA.

Technical note: Pinning only minimum versions keeps compatibility wide during dev; consider locking exact versions for production reproducibility.

---

### `custom_types.py`
- `import pydantic`: Pydantic v2‑style BaseModel (paired with `pydantic_core`).
- `class RAGChunkAndSrc`: Holds `chunks: list[str]` and optional `source_id: str` to identify a document’s origin (e.g., filename). Used to pass chunked data between steps.
- `class RAGUpsertResult`: Simple count of `ingested` chunks, a minimal yet useful metric for ingestion telemetry.
- `class RAGSearchResult`: The retrieval stage output – `contexts` (texts) and `sources` (unique identifiers of chunk origins).
- `class RAGQueryResult`: Final answer payload with `answer`, `sources`, and `num_contexts`. Improves downstream typing and front‑end expectations.

Rationale: Strong typing improves reliability across Inngest step boundaries and when serializing/deserializing data.

---

### `data_loader.py`
- `import google.generativeai as genai`: single vendor for both embeddings and generation reduces operational complexity.
- `from llama_index.readers.file import PDFReader`: robust PDF parsing abstraction.
- `from llama_index.core.node_parser import SentenceSplitter`: consistent, configurable text chunking.
- `load_dotenv()`: loads `.env` early; required for `GEMINI_API_KEY`.
- `genai.configure(api_key=os.getenv("GEMINI_API_KEY"))`: sets Gemini SDK configuration globally.
- `embed_model = "models/text-embedding-004"`: current Gemini embedding model; returns 768‑dimensional vectors.
- `embed_dim = 768`: used to coordinate with vector store (Qdrant) vector size.
- `splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)`: chunking trade‑off between context size and retrieval specificity.

Functions:
- `load_and_chunk_pdf(path: str)`:
  - `PDFReader().load_data(file=path)`: returns a list of doc objects; we filter for `.text`.
  - Aggregates text and splits via the `SentenceSplitter`.
  - Returns `list[str]` chunks for embedding.
- `embed_text(texts: list[str]) -> list[list[float]]`:
  - Iterates per text; calls `genai.embed_content(model=..., task_type="retrieval_document")`.
  - Appends `result['embedding']` to the list.
  - Returns dense vectors as lists of floats.

Rationale: Per‑text embedding is simpler but can be batched for throughput and rate‑limit efficiency later.

---

### `vector_db.py`
- `from qdrant_client import QdrantClient`: official client eases collection creation and search.
- `VectorParams(size=dim, distance=Distance.COSINE)`: cosine similarity aligns with semantic embeddings.

`class QdrantStorage`:
- `__init__(url="http://localhost:6333", collection="docs", dim=768)`:
  - Connects to local Qdrant.
  - Creates collection if absent with correct dimensionality and distance metric.
- `upsert(ids, vectors, payloads)`:
  - Builds `PointStruct` per vector; payload stores `source` and `text` to reconstruct context and bibliographic info.
- `search(query_vector, top_k=5)`:
  - Executes search with payloads.
  - Extracts `text` into `contexts` and dedupes `sources` via a `set`.

Rationale: Minimal, focused adapter isolates Qdrant concerns behind a small, testable API.

---

### `main.py` (FastAPI + Inngest orchestration)

Imports:
- `logging`, `FastAPI` – app server basics
- `inngest`, `inngest.fast_api` – function definition + FastAPI integration
- `custom_types` – Pydantic models for contract reliability
- `uuid` – deterministic UUIDv5 used for idempotent chunk IDs
- `data_loader` – PDF loading, chunking, embedding
- `vector_db` – Qdrant adapter
- `dotenv` – env loading; `google.generativeai` – LLM calls

Initialization:
- `load_dotenv()` loads API keys.
- `inngest_client = inngest.Inngest(app_id="rag_app", logger=..., is_production=False)` – names the app and ties into dev logger.

Function: `Ingest PDF`
- Trigger: `rag/ingest_pdf` event.
- Step `_load(pdf_path, source_id)`:
  - Calls `load_and_chunk_pdf`.
  - Wraps into `RAGChunkAndSrc` for typed handoff.
- Step `_upsert(chunksAndSrc)`:
  - Rehydrates `RAGChunkAndSrc`; embeds chunks via `embed_text`.
  - Builds deterministic IDs: `uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")` – ensures stable IDs across retries.
  - Payloads include `source` and raw `text` for provenance in search.
  - `QdrantStorage().upsert(...)` persists vectors.
- Steps are executed via `ctx.step.run(...)`, making progress observable and retryable.

Function: `Query PDF`
- Trigger: `rag/query_pdf_ai` event.
- Step `_search(question, top_k)`:
  - Embeds the question.
  - Searches Qdrant; returns `RAGSearchResult` payload with contexts and sources.
- Prompt assembly:
  - Formats a user prompt with the retrieved contexts.
- Step `_call_gemini(prompt)`:
  - `genai.configure(api_key=...)` is called defensively before LLM use.
  - Uses `GenerativeModel('gemini-2.5-flash')` with `max_output_tokens=1024`, `temperature=0.3` for concise, grounded answers.
- Returns final dict: `{"answer": ..., "sources": ..., "num_contexts": ...}`.

FastAPI Integration:
- `app = FastAPI()` creates the app.
- `inngest.fast_api.serve(app, inngest_client, functions=[ingest_pdf, query_pdf_ai])` mounts Inngest handler under `/api/inngest` and registers functions.

Rationale: Event triggers separate ingestion/query lifecycles, enabling offline workloads and better UX.

---

### `streamlit_app.py` (UI/UX and Inngest client)

Imports and Setup:
- `asyncio`, `time`, `requests`, `os`, `Path`: standard libs for async triggers, polling, filesystem operations.
- `streamlit as st`: UI framework; `inngest`: client SDK; `dotenv`: env.
- `st.set_page_config(...)`: sets title, icon, and layout.
- Large CSS block via `st.markdown(..., unsafe_allow_html=True)`: implements a modern, gradient‑styled UI with custom fonts, glossy buttons, and cards.

Inngest Client:
- `@st.cache_resource` `get_inngest_client()` returns a cached Inngest client for app lifetime; reduces re‑instantiation costs and preserves configuration.

File Upload and Ingest Event:
- `save_uploaded_pdf(file) -> Path`: ensures `uploads/` exists, writes bytes, returns path.
- `send_rag_ingest_event(pdf_path: Path)`: emits `rag/ingest_pdf` with `pdf_path` and `source_id` = filename.
- On upload: shows spinner, triggers event (via `asyncio.run`), sleeps briefly, then displays success.

Query Form and Result Polling:
- `send_rag_query_event(question, top_k)`: emits `rag/query_pdf_ai`; returns event ID.
- `_inngest_api_base()`: defaults to `http://127.0.0.1:8288/v1`, overridable via `INNGEST_API_BASE`.
- `fetch_runs(event_id)`: calls Inngest REST API to get runs for the event.
- `wait_for_run_output(...)`: polls until status is a success terminal state, then returns the step output.
- Streamlit form (`with st.form(...)`): captures question and `top_k`, sends event, waits for output, renders answer and sources.

Footer:
- Social links with styled buttons.

Rationale: Streamlit provides a fast local UX; explicit polling of Inngest runs makes the async workflow transparent and robust.

---

### `Commands.txt`
Contains succinct dev commands for:
- Running FastAPI via Uvicorn
- Starting Inngest dev server pointing to FastAPI’s Inngest endpoint
- Running local Qdrant with storage volume mapped to `qdrant_storage/`

These reflect the minimum services needed for the end‑to‑end flow.

---

### `.gitignore`
- Ignores Python build artifacts, caches, virtual envs, `.env`, and generic `*.txt`.
- Note: `*.txt` will also ignore `Commands.txt`; consider removing that pattern or renaming `Commands.md` if you want it tracked.
- Ensure `.env` is not committed with real keys.

---

### `fastapi/` directory
- Present but empty; reserved for future modularization (routers, dependencies, middleware). For now, `main.py` holds the minimal FastAPI integration.

---

### `qdrant_storage/`
- Qdrant’s on‑disk storage mount for the `docs` collection.
- Includes segments, payload storage, vector storage, and WAL files.
- Critical for data persistence across container restarts in local dev.

---

## API and Events

### Inngest Functions
- `rag/ingest_pdf` ("Ingest PDF") – Input:
  - `pdf_path: str`
  - `source_id: str` (default: filename)
  - Output: `{ ingested: int }`

- `rag/query_pdf_ai` ("Query PDF") – Input:
  - `question: str`
  - `top_k: int` (default 5)
  - Output: `{ answer: str, sources: list[str], num_contexts: int }`

Mount Path: FastAPI integrates Inngest under `/api/inngest`.

---

## Technical Rationale and Trade‑offs

- **Embeddings & LLM (Gemini)**: Using the same vendor reduces impedance mismatch and simplifies auth. The chosen model `text-embedding-004` is widely used with 768 dims, pairing with cosine similarity. Generation via `gemini-2.5-flash` balances speed and quality.
- **Chunking**: `chunk_size=1000` and `chunk_overlap=200` are pragmatic defaults. Larger chunks can improve coherence but risk diluting retrieval; overlap helps preserve context continuity.
- **UUIDv5 IDs**: Deterministically derived from `source_id` and index; idempotent upserts and repeatable ingestion runs without duplicate points.
- **Qdrant**: Cosine distance aligns with normalized semantic vectors; the client makes collection creation simple. Alternative backends include Milvus, Weaviate, or pgvector; Qdrant is lightweight and easy to Dockerize locally.
- **Event‑driven orchestration**: Inngest provides step semantics (visibility, retries, outputs) and an approachable local dev story. Alternatives: Celery/RQ (queues), Temporal, Argo Workflows. Inngest’s function steps map neatly to RAG phases.
- **Streamlit UI**: Fast iteration for internal tooling. For public‑facing apps, consider a React/Next.js front‑end and an API gateway.

---

## Security and Operational Considerations

- **Secrets**: Never commit real API keys. Use `.env` locally and a secure secrets manager in production. If keys were ever committed, rotate immediately.
- **Rate Limits**: Embedding per chunk can be API‑intensive. Add client‑side batching and exponential backoff with jitter; consider concurrency limits.
- **PII/Data Sensitivity**: If PDFs may contain sensitive data, consider encryption at rest for `qdrant_storage/`, access control, and redaction pipelines.
- **Prompt Injection**: Sanitize retrieved context and possibly cite sources inline. Consider retrieval‑side filtering for unexpected content.
- **Observability**: In production, add structured logging, metrics around ingestion counts, query latency, and LLM costs.

---

## Performance and Scaling

- **Batch Embedding**: Replace per‑chunk calls with batch endpoints if available; parallelize with rate‑limit awareness.
- **Index Params**: Expose HNSW parameters (M, ef_construction) and search parameters (ef) via configuration.
- **Caching**: Cache embeddings for unchanged text; cache query results for popular questions.
- **Sharding**: For very large corpora, shard by `source_id` or topic; Qdrant supports collections/partitions.

---

## Testing and Validation

- Unit‑test `data_loader.load_and_chunk_pdf` using small PDFs and synthetic text.
- Unit‑test `embed_text` with mocked Gemini client to ensure request/response handling.
- Integration‑test `QdrantStorage` against ephemeral dockerized Qdrant.
- E2E test: upload, ingest, query, validate non‑empty answer and sources.

---

## Troubleshooting

- Qdrant not reachable: ensure Docker container is running on `localhost:6333` and port not blocked.
- Inngest runs don’t appear: verify Inngest CLI is running and `-u` URL matches FastAPI `/api/inngest` endpoint.
- Empty contexts: verify `payload.text` is populated during upsert and chunking produced non‑empty strings.
- Authentication errors: ensure `GEMINI_API_KEY` is set; avoid mixing multiple conflicting Google API keys in the same process.

---

## Future Enhancements

- Switch to streaming answers in UI; add citations inline.
- Add document metadata (title, author, page numbers) into payloads to improve provenance.
- Support additional file types (DOCX, HTML) with appropriate readers.
- Add background job telemetry in UI (run history, statuses).
- Implement deletion by `source_id` and re‑ingest flows.

---

## Quick Start (TL;DR)

1. Start Qdrant:
   ```bash
   docker run -d -p 6333:6333 -v "${PWD}/qdrant_storage:/qdrant/storage" qdrant/qdrant
   ```
2. Start FastAPI:
   ```bash
   uv run uvicorn main:app --reload
   ```
3. Start Inngest dev server:
   ```bash
   npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
   ```
4. Launch Streamlit UI:
   ```bash
   uv run streamlit run streamlit_app.py
   ```
5. Upload a PDF, then ask questions.

---

This README is intended to communicate the system’s intent, design, and implementation details to future maintainers and reviewers. It balances step‑by‑step commentary with broader architectural rationale to demonstrate a deep understanding of the app.


