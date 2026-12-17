<p align="center">
  <img src="assets/banner.png" alt="PDF RAG Pipeline: PDFs are chunked, embedded and stored in Qdrant; questions are embedded, matched to the closest chunks and answered by Gemini with the source" width="100%">
</p>

<p align="center">
  <a href="https://github.com/McShnaib/RAGproductionAPP/actions/workflows/ci.yml"><img src="https://github.com/McShnaib/RAGproductionAPP/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-1971c2" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/API-FastAPI-e8590c" alt="FastAPI">
  <img src="https://img.shields.io/badge/workflows-Inngest-1971c2" alt="Inngest">
  <img src="https://img.shields.io/badge/vectors-Qdrant-e8590c" alt="Qdrant">
</p>

Upload a PDF, ask a question, and get an answer based on the document, with its source. Ingestion and questions run as background workflows, so a failed step is retried by itself instead of starting the whole job again.

> **Status:** built in October 2025 and not actively maintained. Google has since retired the embedding model it uses (`text-embedding-004`), so running it live means switching to a current model in `data_loader.py`. The tests don't call Gemini and still run.

<img src="screenshots/inngest-dev-server.png" alt="A query run in the Inngest dashboard, with the timing of each step" width="100%">

## Design choices

| Choice | Why |
|---|---|
| **Separate workflow steps** | If Gemini fails while answering, only that step is retried. The search isn't repeated. |
| **Fixed chunk IDs** | IDs come from the file name and position, so a retry overwrites chunks and never duplicates them. |
| **Different embeddings for questions and documents** | Gemini has a separate task type for each when searching. |
| **1,000-token chunks with 200 overlap** | Big enough to keep an idea together, with overlap so nothing is lost at the edges. |
| **Limits** | Each file can be ingested once an hour, and each user can ask 10 questions a minute. |

## Running it

You need [uv](https://docs.astral.sh/uv/), Docker, Node.js and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/McShnaib/RAGproductionAPP.git
cd RAGproductionAPP
uv sync
cp .env.example .env      # then add your key
```

Run each of these in its own terminal:

```bash
docker run -p 6333:6333 -v "${PWD}/qdrant_storage:/qdrant/storage" qdrant/qdrant
uv run uvicorn main:app --reload
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
uv run streamlit run streamlit_app.py
```

<img src="screenshots/frontend.png" alt="The upload and question page" width="100%">

## Tests

```bash
uv run pytest
```

The tests run both workflows from start to finish on a 12-page sample PDF, with a fake Gemini and in-memory Qdrant. They need no API key and no Docker.

## Project structure

| File | Purpose |
|---|---|
| `main.py` | FastAPI app and the two Inngest workflows |
| `data_loader.py` | PDF loading, chunking and embeddings |
| `vector_db.py` | Qdrant storage |
| `streamlit_app.py` | Interface |

## Limitations

- It's set up for local use, with no login or deployment.
- Scanned PDFs without a text layer aren't supported.
- Sources are shown per file, not per page.
