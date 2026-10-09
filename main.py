import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from custom_types import RAGChunkAndSrc, RAGQueryResult, RAGSearchResult, RAGUpsertResult
import uuid
from data_loader import load_and_chunk_pdf, embed_text
from vector_db import QdrantStorage
import os
from dotenv import load_dotenv
import google.generativeai as genai
import datetime

load_dotenv()

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False
)

@inngest_client.create_function(
    fn_id="Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
    rate_limit=inngest.RateLimit(
        limit=1,
        period=datetime.timedelta(hours=1),
        key="event.data.source_id",
    ),
)
async def ingest_pdf(ctx: inngest.Context):
    pdf_path = ctx.event.data["pdf_path"]
    source_id = ctx.event.data.get("source_id", pdf_path)
    
    def _load(pdf_path: str, source_id: str) -> dict:
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id).model_dump()

    def _upsert(chunksAndSrc: dict) -> dict:
        chunks_obj = RAGChunkAndSrc(**chunksAndSrc)
        chunks = chunks_obj.chunks
        source_id = chunks_obj.source_id
        vectors = embed_text(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        storage = QdrantStorage()
        storage.upsert(ids, vectors, payloads)
        return RAGUpsertResult(ingested=len(chunks)).model_dump()

    chunks_and_src = await ctx.step.run("load_and_chunk", lambda: _load(pdf_path, source_id))
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src))

    return ingested


@inngest_client.create_function(
    fn_id="Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
    throttle=inngest.Throttle(
        limit=10,
        period=datetime.timedelta(seconds=60),
        key="event.data.user_id",
        burst=3,
    ),
)
async def query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5):
        query_vector = embed_text([question], task_type="retrieval_query")[0]
        storage = QdrantStorage()
        found = storage.search(query_vector, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"]).model_dump()
    
    question = ctx.event.data["question"]
    top_k = ctx.event.data.get("top_k", 5)
    found_dict = await ctx.step.run("embed-and-search", lambda: _search(question, top_k), output_type=RAGSearchResult)
    found = RAGSearchResult(**found_dict)
    context_block = "\n\n".join(f"- {c}" for c in found.contexts)
    user_prompt = (
        "use the following context to answer the question:\n\n"
        f"{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    def _call_gemini(prompt: str) -> str:
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        full_prompt = (
            "You are a helpful assistant that can answer questions about the following context.\n\n"
            f"{prompt}"
        )
        
        response = model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=1024,
                temperature=0.3,
            )
        )
        
        return response.text

    answer = await ctx.step.run("llm-answer", lambda: _call_gemini(user_prompt))
    return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)}

app = FastAPI()

inngest.fast_api.serve(app, inngest_client, functions=[ingest_pdf, query_pdf_ai])
