import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from custom_types import RAGChunkAndSrc, RAGQueryResult, RAGSearchResult, RAGUpsertResult
import uuid
from data_loader import load_and_chunk_pdf, embed_text
from vector_db import QdrantStorage

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False
)

@inngest_client.create_function(
    fn_id="Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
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

app = FastAPI()

inngest.fast_api.serve(app, inngest_client, functions=[ingest_pdf])