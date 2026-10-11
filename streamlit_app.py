import asyncio
from pathlib import Path
import time
import uuid

import streamlit as st
import inngest
from dotenv import load_dotenv
import os
import requests

load_dotenv()

st.set_page_config(page_title="RAG Ingest PDF", page_icon="📄", layout="centered")

st.markdown("""
<style>
    /* Import Inter font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    
    /* Main background */
    .stApp {
        background: linear-gradient(180deg, #0B0E2C 0%, #1A1F4B 100%) !important;
    }
    
    /* Main content area */
    .main .block-container {
        padding: 2rem 1rem;
        max-width: 800px;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #FFFFFF !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }
    
    h1 {
        font-size: 24px !important;
        margin-bottom: 24px !important;
    }
    
    h2 {
        font-size: 20px !important;
    }
    
    /* Text */
    p, label, .stMarkdown {
        color: #B0B3C5 !important;
        font-size: 16px;
        line-height: 1.4;
    }
    
    /* Cards/Panels */
    div[data-testid="stFileUploader"], 
    div[data-testid="stForm"],
    .stAlert {
        background: rgba(255, 255, 255, 0.06) !important;
        backdrop-filter: blur(20px);
        border-radius: 24px !important;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 24px !important;
        box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.4);
    }
    
    /* File Uploader specific */
    div[data-testid="stFileUploader"] {
        border: 2px dashed rgba(0, 198, 255, 0.3) !important;
    }
    
    div[data-testid="stFileUploader"]:hover {
        border-color: rgba(0, 198, 255, 0.6) !important;
        box-shadow: 0 0 20px rgba(0, 198, 255, 0.3);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #00C6FF, #8E2DE2) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 0.5rem 2rem !important;
        font-weight: 500 !important;
        font-size: 16px !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 0 12px rgba(0, 198, 255, 0.6);
    }
    
    .stButton > button:hover {
        transform: scale(0.96);
        box-shadow: 0 0 20px rgba(0, 198, 255, 0.8) !important;
    }
    
    /* Form submit button */
    .stFormSubmitButton > button {
        background: linear-gradient(90deg, #00C6FF, #8E2DE2) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 0.5rem 2rem !important;
        font-weight: 500 !important;
        font-size: 16px !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 0 12px rgba(0, 198, 255, 0.6);
        width: 100%;
    }
    
    .stFormSubmitButton > button:hover {
        transform: scale(0.96);
        box-shadow: 0 0 20px rgba(0, 198, 255, 0.8) !important;
    }
    
    /* Text Input */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.9) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 16px !important;
        color: #000000 !important;
        padding: 12px 16px !important;
        font-size: 16px !important;
    }
    
    .stTextInput > div > div > input::placeholder {
        color: #6E7191 !important;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #00C6FF !important;
        box-shadow: 0 0 12px rgba(0, 198, 255, 0.4) !important;
    }
    
    /* Number Input */
    .stNumberInput > div > div > input {
        background: rgba(255, 255, 255, 0.9) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 16px !important;
        color: #000000 !important;
        padding: 12px 16px !important;
        font-size: 16px !important;
    }
    
    .stNumberInput > div > div > input:focus {
        border-color: #00C6FF !important;
        box-shadow: 0 0 12px rgba(0, 198, 255, 0.4) !important;
    }
    
    /* Labels */
    .stTextInput label, .stNumberInput label {
        color: #FFFFFF !important;
        font-weight: 500 !important;
        font-size: 14px !important;
        margin-bottom: 8px !important;
    }
    
    /* Divider */
    hr {
        border-color: rgba(255, 255, 255, 0.1) !important;
        margin: 32px 0 !important;
    }
    
    /* Success message */
    .stSuccess {
        background: rgba(0, 198, 255, 0.15) !important;
        border-left: 4px solid #00C6FF !important;
        border-radius: 16px !important;
        color: #00FFF0 !important;
        padding: 16px !important;
    }
    
    /* Caption */
    .stCaption {
        color: #6E7191 !important;
        font-size: 14px !important;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #00C6FF !important;
    }
    
    /* Subheader */
    .stMarkdown h3 {
        color: #FFFFFF !important;
        font-weight: 600 !important;
        margin-top: 24px !important;
        text-shadow: 0 0 10px rgba(0, 198, 255, 0.3);
    }
    
    /* List items */
    li {
        color: #B0B3C5 !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="rag_app", is_production=False)


def save_uploaded_pdf(file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / file.name
    file_bytes = file.getbuffer()
    file_path.write_bytes(file_bytes)
    return file_path


async def send_rag_ingest_event(pdf_path: Path) -> None:
    client = get_inngest_client()
    await client.send(
        inngest.Event(
            name="rag/ingest_pdf",
            data={
                "pdf_path": str(pdf_path.resolve()),
                "source_id": pdf_path.name,
            },
        )
    )


if "user_id" not in st.session_state:
    st.session_state.user_id = str(uuid.uuid4())

st.title("Upload a PDF to Ingest")
uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is not None and st.session_state.get("ingested_file") != uploaded.file_id:
    with st.spinner("Uploading and triggering ingestion..."):
        path = save_uploaded_pdf(uploaded)
        asyncio.run(send_rag_ingest_event(path))
        time.sleep(0.3)
    st.session_state.ingested_file = uploaded.file_id

if uploaded is not None:
    st.success(f"Triggered ingestion for: {uploaded.name}")
    st.caption("You can upload another PDF if you like.")

st.divider()
st.title("Ask a question about Data in the vector database")


async def send_rag_query_event(question: str, top_k: int) -> None:
    client = get_inngest_client()
    result = await client.send(
        inngest.Event(
            name="rag/query_pdf_ai",
            data={
                "question": question,
                "top_k": top_k,
                "user_id": st.session_state.user_id,
            },
        )
    )

    return result[0]


def _inngest_api_base() -> str:
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")


def fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    return data.get("data", [])


def wait_for_run_output(event_id: str, timeout_s: float = 120.0, poll_interval_s: float = 0.5) -> dict:
    start = time.time()
    last_status = None
    while True:
        runs = fetch_runs(event_id)
        if runs:
            run = runs[0]
            status = run.get("status")
            last_status = status or last_status
            if status in ("Completed", "Succeeded", "Success", "Finished"):
                return run.get("output") or {}
            if status in ("Failed", "Cancelled"):
                raise RuntimeError(f"Function run {status}")
        if time.time() - start > timeout_s:
            raise TimeoutError(f"Timed out waiting for run output (last status: {last_status})")
        time.sleep(poll_interval_s)


with st.form("rag_query_form"):
    question = st.text_input("Your question")
    top_k = st.number_input("How many chunks to retrieve", min_value=1, max_value=20, value=5, step=1)
    submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        with st.spinner("Sending event and generating answer..."):
            event_id = asyncio.run(send_rag_query_event(question.strip(), int(top_k)))
            output = wait_for_run_output(event_id)
            answer = output.get("answer", "")
            sources = output.get("sources", [])

        st.subheader("Answer")
        st.write(answer or "(No answer)")
        if sources:
            st.caption("Sources")
            for s in sources:
                st.write(f"- {s}")

st.divider()

# Footer with social links
st.markdown("""
<div style="text-align: center; margin-top: 48px; margin-bottom: 24px;">
    <p style="color: #6E7191; font-size: 14px; margin-bottom: 16px;">Connect with me</p>
    <div style="display: flex; justify-content: center; gap: 24px;">
        <a href="https://github.com/McShnaib" target="_blank" style="
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 10px 20px;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 50px;
            color: #FFFFFF;
            text-decoration: none;
            font-size: 14px;
            font-weight: 500;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 0 12px rgba(0, 198, 255, 0.3);
        " onmouseover="this.style.boxShadow='0 0 20px rgba(0, 198, 255, 0.6)'; this.style.transform='scale(1.05)';" 
           onmouseout="this.style.boxShadow='0 0 12px rgba(0, 198, 255, 0.3)'; this.style.transform='scale(1)';">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/>
            </svg>
            GitHub
        </a>
        <a href="https://www.linkedin.com/in/mcshnaib/" target="_blank" style="
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 10px 20px;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 50px;
            color: #FFFFFF;
            text-decoration: none;
            font-size: 14px;
            font-weight: 500;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 0 12px rgba(142, 45, 226, 0.3);
        " onmouseover="this.style.boxShadow='0 0 20px rgba(142, 45, 226, 0.6)'; this.style.transform='scale(1.05)';" 
           onmouseout="this.style.boxShadow='0 0 12px rgba(142, 45, 226, 0.3)'; this.style.transform='scale(1)';">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                <path d="M19 0h-14c-2.761 0-5 2.239-5 5v14c0 2.761 2.239 5 5 5h14c2.762 0 5-2.239 5-5v-14c0-2.761-2.238-5-5-5zm-11 19h-3v-11h3v11zm-1.5-12.268c-.966 0-1.75-.79-1.75-1.764s.784-1.764 1.75-1.764 1.75.79 1.75 1.764-.783 1.764-1.75 1.764zm13.5 12.268h-3v-5.604c0-3.368-4-3.113-4 0v5.604h-3v-11h3v1.765c1.396-2.586 7-2.777 7 2.476v6.759z"/>
            </svg>
            LinkedIn
        </a>
    </div>
</div>
""", unsafe_allow_html=True)
