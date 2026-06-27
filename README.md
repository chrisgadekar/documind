# DocuMind — RAG Document Q&A Assistant

Ask plain-English questions over your PDFs and get **source-grounded answers**
that cite the page they came from. Built to demonstrate a practical
Retrieval-Augmented Generation (RAG) workflow end to end.

**Stack:** Python · FastAPI · LangChain (chunking) · ChromaDB (vector search) ·
local embeddings (all-MiniLM-L6-v2) · Ollama for free local generation.

### Features
- **Grounded answers with citations** — every answer links to the exact source
  pages; click a citation to read the retrieved passage (with the query terms
  highlighted). Refuses to answer when the info isn't in the documents.
- **Multi-document** — upload several PDFs and query one or all of them.
- **Conversational memory** — follow-ups ("and sick leave?") resolve against the
  earlier turns via history-aware retrieval.
- **Scanned-PDF OCR** — pages with no text layer are auto-OCR'd (pypdfium2 +
  RapidOCR). Pure-pip, no system binaries, no API key.
- **Live metrics** — each answer reports latency, chunks used, and token counts.
- **Streaming UI** — token-by-token answers, drag-drop upload, light/dark theme,
  clear & export conversation.
- **Free & swappable LLM** — runs locally on Ollama; switch to any
  OpenAI-compatible endpoint (e.g. Groq) with one env var.

## How it works

```
PDF ─► pdfplumber (extract text per page)
    ─► LangChain RecursiveCharacterTextSplitter (overlapping chunks)
    ─► ChromaDB (embed + store, local MiniLM embeddings)

Question ─► embed ─► top-k cosine search in ChromaDB
         ─► build grounded prompt (context + question)
         ─► LLM (Ollama, streamed) ─► answer with [p.N] citations
```

Answers are restricted to retrieved context, so the model says "not found"
instead of hallucinating, and every answer ships with its source pages.

**Scanned PDFs:** pages with no text layer are automatically OCR'd
(pypdfium2 renders the page → RapidOCR reads it), so image-only documents
work too — no system binaries, no API key.

## Run it

```bash
# 1. Install Python deps
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Start the free local LLM (already downloaded under .ollama/)
./serve_llm.sh                 # leave running in its own terminal

# 3. Start the app (in a second terminal)
./run.sh                       # or: uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000 → upload a PDF → ask questions.
A sample is included: `samples/acme_employee_handbook.pdf`.

> No GPU or paid API key required — Ollama runs locally on CPU.
> First-time setup of Ollama (no root needed):
> ```bash
> mkdir -p .ollama && curl -fsSL \
>   https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst \
>   | tar --zstd -x -C .ollama
> ./serve_llm.sh &                       # start server
> OLLAMA_MODELS="$PWD/.ollama/models" .ollama/bin/ollama pull llama3.2:3b
> ```
> To use a free cloud endpoint instead (e.g. Groq), copy `.env.example`
> to `.env` and set `LLM_PROVIDER=openai_compatible`.

## Demo questions (against the sample handbook)

| Ask | Grounded answer cites |
|-----|----------------------|
| "How many annual leave days do I get and how much carries over?" | p.2 |
| "Who approves an expense of INR 30,000?" | p.3 |
| "What is the screen-lock requirement for remote devices?" | p.2 |
| "What is Acme's stock ticker symbol?" | *declines — not in document* |

## API

| Method | Route            | Purpose                                       |
|--------|------------------|-----------------------------------------------|
| POST   | `/api/upload`    | Upload + index a PDF (OCR fallback for scans) |
| POST   | `/api/chat`      | Ask a question — SSE: sources, tokens, meta   |
| GET    | `/api/documents` | List indexed documents                        |
| DELETE | `/api/documents` | Clear all indexed documents                   |
| GET    | `/api/health`    | Health + active LLM provider                  |

`/api/chat` accepts `{question, doc_id?, history?}` and streams Server-Sent
Events: a `sources` event (cited passages), `token` events (the streamed
answer), and a final `meta` event (latency, chunk count, token usage).

## Evaluation

A small harness measures retrieval accuracy and answer faithfulness against a
labelled Q&A set, and reports latency / token usage:

```bash
python -m eval.eval        # needs the LLM running (./serve_llm.sh)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest                     # ingest, vector store, and API (LLM mocked)
```

## Docker

Run the whole stack (app + Ollama) with one command:

```bash
docker compose up -d
docker compose exec ollama ollama pull llama3.2:3b   # one-time
# open http://localhost:8000
```

For a public deploy without a GPU, build just the app image and point it at a
free cloud LLM: set `LLM_PROVIDER=openai_compatible` + `OPENAI_API_KEY` (Groq)
and deploy the container to any host (Render / Railway / Fly).

## Project layout

```
app/
  config.py       settings (.env-driven)
  ingest.py       PDF -> page-aware overlapping chunks (+ OCR fallback)
  ocr.py          scanned-page OCR (pypdfium2 render + RapidOCR)
  vectorstore.py  ChromaDB embed / store / similarity search
  llm.py          streaming LLM client (Ollama default, swappable)
  rag.py          retrieve (+history) -> grounded prompt -> stream
  main.py         FastAPI routes + SSE streaming
static/index.html chat UI (streaming, multi-doc, metrics, themes)
eval/             evaluation harness + labelled Q&A set
tests/            pytest suite
Dockerfile, docker-compose.yml
```
