"""
app.py
------
Streamlit front end for the Domain-Specific RAG Chatbot.

Layout:
    Sidebar  -> PDF uploader, Process Documents button, LLM provider /
                API key settings, document list, Clear Chat button.
    Main     -> Chat history and chat input box. Each answer shows the
                supporting sources (document + page) in an expander.
"""

from __future__ import annotations

import os
import tempfile
import time

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline
from vector_store import VectorStore
from llm_client import LLMClient, LLMError, get_api_key

load_dotenv()

VECTOR_STORE_DIR = "vector_store/saved_index"

# ----------------------------------------------------------------------
# Page config + styling
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Domain RAG Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Overall canvas */
    .stApp {
        background: linear-gradient(180deg, #f7f9fc 0%, #eef1f8 100%);
    }

    /* Header banner */
    .app-header {
        padding: 1.4rem 1.8rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #1e3a8a 0%, #2563eb 55%, #3b82f6 100%);
        color: white;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.25);
    }
    .app-header h1 {
        margin: 0;
        font-size: 1.6rem;
        font-weight: 700;
    }
    .app-header p {
        margin: 0.3rem 0 0 0;
        opacity: 0.9;
        font-size: 0.92rem;
    }

    /* Chat bubbles */
    .chat-bubble-user {
        background: #2563eb;
        color: white;
        padding: 0.75rem 1rem;
        border-radius: 16px 16px 4px 16px;
        margin: 0.4rem 0;
        max-width: 85%;
        margin-left: auto;
        box-shadow: 0 2px 8px rgba(37,99,235,0.18);
    }
    .chat-bubble-bot {
        background: white;
        color: #1f2937;
        padding: 0.75rem 1rem;
        border-radius: 16px 16px 16px 4px;
        margin: 0.4rem 0;
        max-width: 85%;
        border: 1px solid #e5e7eb;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    .source-pill {
        display: inline-block;
        background: #eef2ff;
        color: #3730a3;
        border-radius: 999px;
        padding: 0.15rem 0.7rem;
        font-size: 0.78rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
        border: 1px solid #c7d2fe;
    }

    .status-pill-ready {
        background: #dcfce7;
        color: #166534;
        border-radius: 999px;
        padding: 0.25rem 0.8rem;
        font-size: 0.82rem;
        font-weight: 600;
        display: inline-block;
    }
    .status-pill-empty {
        background: #fef3c7;
        color: #92400e;
        border-radius: 999px;
        padding: 0.25rem 0.8rem;
        font-size: 0.82rem;
        font-weight: 600;
        display: inline-block;
    }

    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e5e7eb;
    }

    .doc-chip {
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.4rem 0.7rem;
        margin-bottom: 0.4rem;
        font-size: 0.85rem;
        color: #334155;
    }

    .footer-note {
        text-align: center;
        color: #94a3b8;
        font-size: 0.78rem;
        margin-top: 2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
    # Try to reuse a previously saved index so users don't have to
    # re-process documents every time the app restarts.
    st.session_state.vector_store.load(VECTOR_STORE_DIR)

if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline(st.session_state.vector_store)

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of dicts: role, content, sources

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set(st.session_state.vector_store.document_names())


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Setup")

    provider = st.selectbox(
        "Language model provider",
        LLMClient.SUPPORTED_PROVIDERS,
        index=0,
        help="Pick which LLM answers questions using the retrieved context.",
    )

    default_key = get_api_key(provider, None) or ""
    api_key_input = st.text_input(
        f"{provider} API key",
        value="",
        type="password",
        placeholder="Loaded from .env if left blank" if default_key else "Paste your API key",
    )

    model_name = st.text_input(
        "Model name (optional)",
        value="",
        placeholder=LLMClient.DEFAULT_MODELS[provider],
    )

    st.markdown("---")
    st.markdown("### 📄 Documents")

    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        chunk_size = st.number_input("Chunk size", min_value=300, max_value=2000, value=900, step=50)
    with col_b:
        chunk_overlap = st.number_input("Overlap", min_value=0, max_value=400, value=150, step=10)

    process_clicked = st.button("🚀 Process Documents", use_container_width=True, type="primary")

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            progress = st.progress(0.0, text="Starting...")
            total_chunks = 0
            new_files = 0
            for i, uploaded_file in enumerate(uploaded_files):
                if uploaded_file.name in st.session_state.processed_files:
                    continue
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                progress.progress(
                    (i + 0.3) / max(len(uploaded_files), 1),
                    text=f"Extracting text from {uploaded_file.name}...",
                )
                try:
                    n_chunks = st.session_state.pipeline.ingest_pdf(
                        tmp_path,
                        source_name=uploaded_file.name,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                    )
                    total_chunks += n_chunks
                    st.session_state.processed_files.add(uploaded_file.name)
                    new_files += 1
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Failed to process {uploaded_file.name}: {exc}")
                finally:
                    os.remove(tmp_path)

                progress.progress((i + 1) / max(len(uploaded_files), 1), text="Embedding chunks...")

            progress.empty()
            if new_files:
                st.session_state.vector_store.save(VECTOR_STORE_DIR)
                st.success(f"Processed {new_files} document(s), added {total_chunks} chunks.")
            else:
                st.info("All uploaded documents were already processed.")

    # Status + document list
    if st.session_state.vector_store.is_ready():
        st.markdown(
            f'<span class="status-pill-ready">● Ready — '
            f'{len(st.session_state.vector_store.chunks)} chunks indexed</span>',
            unsafe_allow_html=True,
        )
        st.markdown("**Indexed documents:**")
        for doc in st.session_state.vector_store.document_names():
            st.markdown(f'<div class="doc-chip">📄 {doc}</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<span class="status-pill-empty">● No documents indexed yet</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    top_k = st.slider("Chunks retrieved per question", min_value=2, max_value=8, value=4)

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("♻️ Reset Documents (clear index)", use_container_width=True):
        st.session_state.vector_store = VectorStore()
        st.session_state.pipeline = RAGPipeline(st.session_state.vector_store)
        st.session_state.processed_files = set()
        st.session_state.messages = []
        import shutil

        if os.path.exists(VECTOR_STORE_DIR):
            shutil.rmtree(VECTOR_STORE_DIR)
        st.success("Document index cleared.")
        st.rerun()

    st.markdown(
        '<p class="footer-note">Answers are generated only from your '
        "uploaded documents. Always verify high-stakes information.</p>",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <h1>📚 Domain-Specific RAG Chatbot</h1>
        <p>Ask questions about your uploaded PDFs — course notes, policies, manuals, or legal documents.
        Answers are grounded strictly in your documents, with sources shown for every reply.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Render chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-bubble-user">{msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-bubble-bot">{msg["content"]}</div>', unsafe_allow_html=True)
        sources = msg.get("sources") or []
        if sources:
            with st.expander(f"📎 View {len(sources)} source(s)"):
                for s in sources:
                    st.markdown(
                        f'<span class="source-pill">📄 {s.document} — page {s.page} '
                        f"(score {s.score})</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(s.snippet)

# Chat input
question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    st.markdown(f'<div class="chat-bubble-user">{question}</div>', unsafe_allow_html=True)

    resolved_key = get_api_key(provider, api_key_input)

    with st.spinner("Thinking..."):
        if not resolved_key:
            answer_text = (
                f"No API key found for {provider}. Add one in the sidebar or set it "
                f"in your .env file to enable answer generation."
            )
            sources = []
        else:
            try:
                llm_client = LLMClient(
                    provider=provider,
                    api_key=resolved_key,
                    model=model_name.strip() or None,
                )
                result = st.session_state.pipeline.answer(
                    question=question,
                    llm_client=llm_client,
                    top_k=int(top_k),
                )
                answer_text = result.answer
                sources = result.sources
            except LLMError as exc:
                answer_text = f"Configuration error: {exc}"
                sources = []

    st.session_state.messages.append(
        {"role": "assistant", "content": answer_text, "sources": sources}
    )
    st.rerun()

if not st.session_state.messages:
    st.info(
        "👋 Upload PDFs in the sidebar, click **Process Documents**, then ask a "
        "question below to get started."
    )
