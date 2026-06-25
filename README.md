# Financial RAG (LangChain + LangGraph, free stack)

A FinRAG-style financial document Q&A pipeline built with LangChain + LangGraph,
using only free/local components plus one free-tier LLM key (Groq).

## Stack
- **Embeddings**: `BAAI/bge-small-en-v1.5` via HuggingFace — local, free, no key
- **Vector store**: Chroma — local, free
- **LLM**: Groq (`llama-3.3-70b-versatile`) — free-tier API key from console.groq.com
- **Orchestration**: LangGraph with a corrective loop — bad retrievals get a
  rewritten query and another pass; ungrounded or off-topic answers get
  rejected instead of returned
- **UI**: Streamlit chat interface (`app.py`), or a plain CLI (`main.py`)
- **Multi-turn**: follow-up questions ("how does that compare to last year?")
  get resolved against chat history into a standalone question before retrieval

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env and paste your free Groq key into GROQ_API_KEY
```

## 1. Ingest your financial documents

Drop PDFs (10-Ks, earnings reports, filings) into `data/`, then:

```bash
python ingest.py --source ./data
```

## 2. Ask questions

**CLI:**
```bash
python main.py
```

**Web UI (Streamlit):**
```bash
streamlit run app.py
```
Opens a chat interface in your browser. Conversation history persists across
turns within a session — ask a follow-up like "and how does that compare to
2024?" and it'll resolve "that" against the prior exchange automatically.
Use the "Clear conversation" button in the sidebar to start fresh.

## How the correction loop works

1. `contextualize` — if there's chat history, rewrite the question into a
   standalone one (e.g. "and how does that compare to revenue?" → "How does
   Tesla's net income compare to its revenue?"). Skipped on the first turn.
2. `retrieve` — pull top-k chunks from Chroma for the current question
3. `grade_documents` — an LLM call drops any chunk that isn't actually relevant
4. If nothing relevant survives → `rewrite_query` rephrases the question and
   loops back to `retrieve` (up to `MAX_RETRIES` times)
5. `generate` — answer using only the surviving chunks, with citations
6. `grade_generation` — checks the answer is (a) grounded in the context and
   (b) actually addresses the question; if either check fails, it loops back
   to `rewrite_query` instead of returning a bad answer

## Known limitations

- PDF tables (common in financial filings) extract poorly with the basic
  `PyPDFLoader` — for table-heavy documents, swap in `unstructured` or
  `pdfplumber` for table-aware chunking.
- Each grading step is an extra LLM call, so this is slower than a plain
  retrieve-then-generate chain. That's the accuracy/latency trade-off.
- Chat history is per-session only (in-memory) — refreshing the Streamlit
  page or restarting the CLI clears it.