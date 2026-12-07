# RAG lab

A local PDF question-answering lab using Ollama, LangChain, Chroma, FastAPI and Streamlit.

## Setup

Install Docker, Docker Compose and uv. The project uses Python 3.12.

```sh
uv sync
docker compose up -d
docker compose exec ollama ollama list
```

If missing, download the two models:

```sh
docker compose exec ollama ollama pull qwen3-embedding:0.6b
docker compose exec ollama ollama pull qwen3.5:2b
```

The Docker volume retains the models. The service is bound to localhost and uses the CPU by default.

## Run

Run these commands from the project root, in separate terminals:

```sh
uv run uvicorn src.app:app --host 127.0.0.1 --port 8000
```

```sh
uv run streamlit run src/ui_streamlit.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501, select a PDF, and index it before searching. The API documentation is at http://127.0.0.1:8000/docs. Select passages-only to inspect retrieval, or answer with sources for generation. Each excerpt includes a source ID, filename, and physical PDF page.

## Data and limits

The walkthrough paper is [Attention Is All You Need](https://arxiv.org/pdf/1706.03762). See `docs/README.md` for the local PDF sources and hashes; check their reuse terms before redistributing. The PDF must contain selectable text; scanned PDFs need OCR. The upload limit is 25 MiB, 500 pages and 3,000 passages.

Each page is split into windows of at most 160 words with 32 words of overlap. Chroma stores the passage vectors in `chroma/`; `index.sqlite3` records the currently active collection. Indexing another PDF builds a new collection and switches the active document only after success. Older collections remain on disk. If the embedding model changes, rebuild the index. CPU indexing and generation may take time.

The required dense retrieval path is implemented. Optional hybrid search and MMR are not implemented.
