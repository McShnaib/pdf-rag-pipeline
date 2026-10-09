import google.generativeai as genai
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
import os

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
embed_model = "models/text-embedding-004"
embed_dim = 768

splitter = SentenceSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    
    for t in texts:
        chunks.extend(splitter.split_text(t))

    return chunks

def embed_text(texts: list[str], task_type: str = "retrieval_document") -> list[list[float]]:
    embeddings = []
    for text in texts:
        result = genai.embed_content(
            model=embed_model,
            content=text,
            task_type=task_type
        )
        embeddings.append(result['embedding'])
    
    return embeddings
