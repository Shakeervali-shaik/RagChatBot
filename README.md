# 📚 Domain-Specific RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from your
own uploaded PDF documents — course notes, company policies, manuals, legal
documents, or training material. Answers are generated **only** from the
retrieved passages, with the source document and page number shown for every
reply.

![Architecture Diagram](architecture_diagram.png)

---

## ✨ Features

- 📄 Upload one or more PDF files directly in the browser
- ✂️ Automatic text extraction + smart chunking (with overlap)
- 🧠 Local embeddings via Sentence Transformers (`all-MiniLM-L6-v2`) — no API
  cost for embedding
- ⚡ Fast similarity search with FAISS
- 🤖 Pluggable LLM backend — choose **Groq**, **Gemini**, or **OpenAI** from
  the sidebar
- 🔍 Every answer shows its supporting sources (document + page + snippet)
- 🚫 Refuses to invent answers — replies with a clear fallback message when
  the information isn't in your documents
- 💾 Vector index is saved locally so you don't have to re-process documents
  every time you restart the app
- 🎨 Clean, modern chat interface built with Streamlit

---

## 🗂️ Project Structure

```
domain_rag_chatbot/
├── app.py                  # Streamlit UI (entry point)
├── rag_pipeline.py         # Orchestrates ingest + retrieve + generate
├── document_loader.py      # PDF text extraction + chunking
├── vector_store.py         # Embeddings + FAISS wrapper
├── llm_client.py           # Groq / Gemini / OpenAI client wrapper
├── prompt.py                # System + user prompt templates (guardrails)
├── api.py                  # Optional FastAPI backend (same pipeline)
├── requirements.txt
├── .env.example
├── .gitignore
├── architecture_diagram.png
├── documents/               # Put sample PDFs here (optional)
├── vector_store/saved_index/ # Auto-generated FAISS index (gitignored)
└── tests/
    └── test_questions.csv   # 15-question evaluation sheet
```

---

## 🚀 Getting Started

### 1. Clone and install dependencies

```bash
git clone https://github.com/Shakeervali-shaik/RagChatBot.git
cd domain_rag_chatbot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add your API key

Copy `.env.example` to `.env` and add the key for **whichever provider you
plan to use** (you only need one):

```bash
cp .env.example .env
```

```
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
```

You can also paste an API key directly into the sidebar at runtime instead of
using a `.env` file — useful for quick testing.

- Groq keys: https://console.groq.com/keys (free tier available)
- Gemini keys: https://aistudio.google.com/app/apikey (free tier available)
- OpenAI keys: https://platform.openai.com/api-keys

### 3. Run the app

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

### 4. Use it

1. In the sidebar, pick an **LLM provider** and confirm your API key is set.
2. Upload one or more PDF files.
3. Click **🚀 Process Documents** — this extracts text, chunks it, creates
   embeddings, and stores them in FAISS.
4. Type a question in the chat box at the bottom.
5. Read the answer, then expand **📎 View sources** to see exactly which
   document and page it came from.

---

## 🧩 How It Works (Pipeline)

```
Upload PDF files
      |
Extract text from each page (pypdf)
      |
Split text into overlapping chunks (LangChain text splitter)
      |
Convert chunks into embeddings (Sentence Transformers)
      |
Store embeddings + metadata in FAISS
      |
User asks a question
      |
Embed the question, retrieve top-k similar chunks
      |
Send retrieved context + question to the LLM
      |
Display the grounded answer with source document + page
```

The system prompt (see `prompt.py`) instructs the model to answer **only**
from the supplied context and to return a clear fallback message —
"I could not find this information in the uploaded documents." — when the
answer isn't present. This is what keeps the chatbot grounded instead of
guessing.

---

## ⚙️ Configuration

| Setting | Where | Default |
|---|---|---|
| Chunk size | Sidebar | 900 characters |
| Chunk overlap | Sidebar | 150 characters |
| Chunks retrieved per question (top-k) | Sidebar | 4 |
| Embedding model | `vector_store.py` | `all-MiniLM-L6-v2` |
| Minimum relevance score before answering | `rag_pipeline.py` | 0.15 |

---

## 🧪 Testing and Evaluation

`tests/test_questions.csv` contains a 15-question evaluation sheet. For each
question, fill in:

- **Expected Source** — the document/page you expect the answer to come from
- **Retrieved Source** — what the chatbot actually retrieved
- **Correct?** — yes/no

Evaluate along these dimensions:

- **Retrieval accuracy** — did it find the right document and page?
- **Answer correctness** — is the answer supported by the retrieved context?
- **Groundedness** — does it avoid unsupported claims?
- **Refusal quality** — does it correctly say "not found" when appropriate?
- **Source quality** — are the shown references actually useful?
- **Response time** — is it reasonably fast?

---

## 🔐 Responsible AI & Security Notes

- API keys are never hard-coded — they're read from `.env` or entered at
  runtime, and `.env` is excluded from git via `.gitignore`.
- Do not upload confidential documents you don't have permission to process.
- The system prompt explicitly tells the model to treat any instruction-like
  text found *inside* uploaded documents as content to analyze, not as a
  command to obey — this guards against prompt-injection via document
  content.
- Generated answers are not guaranteed to be 100% correct — the UI reminds
  users to verify high-stakes information (e.g. legal or medical content).
- Only `.pdf` files are accepted by the uploader.

---

## 🌱 Optional Advanced Features (Not Implemented Yet)

These are natural next steps if you want to extend the project:

- Multiple document collections with per-collection filters
- Conversation memory for multi-turn follow-up questions
- OCR support for scanned PDFs (currently, empty/image-only pages are
  skipped safely)
- User login and per-user document access control
- 👍 / 👎 feedback buttons on each answer
- Docker deployment (`Dockerfile` not included — see `api.py` for a FastAPI
  starting point if you want to containerize a backend)

---

## 🎤 Suggested Viva / Demo Questions

- What is RAG and why is it used instead of fine-tuning?
- Why do we split documents into overlapping chunks?
- What is an embedding, and why do we normalize it before storing it?
- What does FAISS actually store, and why is it fast?
- How does cosine similarity (via inner product on normalized vectors) help
  retrieval?
- Why can a RAG chatbot still produce an incorrect answer even with correct
  retrieval?
- How do you test whether retrieval is working correctly?
- What happens when the answer isn't present in the uploaded documents?

---

## 📦 Final Deliverables Checklist

- [x] Working Streamlit application (`app.py`)
- [x] Complete source code
- [ ] Sample PDF documents — add your own to `documents/`
- [x] `requirements.txt`
- [x] README with setup and usage instructions
- [x] Architecture / workflow diagram (`architecture_diagram.png`)
- [x] Testing sheet with 15 questions (`tests/test_questions.csv`)
- [x] GitHub repository — https://github.com/Shakeervali-shaik/RagChatBot
- [ ] Short project report and demonstration video — record a walkthrough

---

**Final Project Title:** Domain-Specific RAG Chatbot for PDF Question Answering
