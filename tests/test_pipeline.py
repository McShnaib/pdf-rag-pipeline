"""Runs the Inngest functions with a fake Gemini and in-memory Qdrant."""

import hashlib
import re
from pathlib import Path
from types import SimpleNamespace

import google.generativeai as genai
import inngest
import pytest
from inngest.experimental import mocked
from qdrant_client import QdrantClient

import data_loader
import main
import vector_db

HANDBOOK = Path(__file__).parent / "handbook.pdf"


@pytest.fixture
def gemini(monkeypatch):
    calls = SimpleNamespace(task_types=[], prompts=[])

    def embed_content(model, content, task_type):
        calls.task_types.append(task_type)
        vector = [0.0] * data_loader.embed_dim
        for word in re.findall(r"\w+", content.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % data_loader.embed_dim] += 1.0
        return {"embedding": vector}

    class FakeModel:
        def __init__(self, name):
            pass

        def generate_content(self, prompt, generation_config):
            calls.prompts.append(prompt)
            return SimpleNamespace(text="a grounded answer")

    monkeypatch.setattr(genai, "embed_content", embed_content)
    monkeypatch.setattr(genai, "GenerativeModel", FakeModel)
    return calls


@pytest.fixture
def storage(monkeypatch):
    client = QdrantClient(":memory:")
    monkeypatch.setattr(vector_db, "QdrantClient", lambda url, timeout: client)
    return vector_db.QdrantStorage()


def run(fn, name, data):
    client = mocked.Inngest(app_id="test")
    return mocked.trigger(fn, inngest.Event(name=name, data=data), client)


def ingest():
    return run(main.ingest_pdf, "rag/ingest_pdf", {"pdf_path": str(HANDBOOK), "source_id": "handbook.pdf"})


def test_pdf_is_split_into_chunks():
    chunks = data_loader.load_and_chunk_pdf(str(HANDBOOK))
    assert len(chunks) == 12
    assert "26 days" in chunks[2]


def test_search_returns_the_closest_chunk(gemini, storage):
    texts = ["cats sleep all day", "bikes need new brakes"]
    payloads = [{"source": "notes.pdf", "text": t} for t in texts]
    storage.upsert([1, 2], data_loader.embed_text(texts), payloads)

    query = data_loader.embed_text(["which bikes need brakes"])[0]
    assert storage.search(query, top_k=1) == {"contexts": ["bikes need new brakes"], "sources": ["notes.pdf"]}


def test_ingest_stores_every_chunk(gemini, storage):
    result = ingest()
    assert result.status is mocked.Status.COMPLETED
    assert result.output == {"ingested": 12}
    assert storage.client.count("docs").count == 12


def test_ingesting_twice_does_not_duplicate(gemini, storage):
    ingest()
    ingest()
    assert storage.client.count("docs").count == 12


def test_query_answers_from_the_document(gemini, storage):
    ingest()
    result = run(main.query_pdf_ai, "rag/query_pdf_ai", {"question": "How many days of annual leave?", "top_k": 3})

    assert result.status is mocked.Status.COMPLETED
    assert result.output == {"answer": "a grounded answer", "sources": ["handbook.pdf"], "num_contexts": 3}
    assert "26 days" in gemini.prompts[0]
    assert gemini.task_types[-1] == "retrieval_query"


def test_missing_pdf_fails(gemini, storage):
    result = run(main.ingest_pdf, "rag/ingest_pdf", {"pdf_path": "nope.pdf"})
    assert result.status is mocked.Status.FAILED
