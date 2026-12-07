"""Turn page passages into a persistent, searchable Chroma collection."""
import sqlite3
import uuid
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from src.ingest import read_pdf

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
DATA_DIR = Path("chroma")
STATE_DB = Path("index.sqlite3")
embedding_model = OllamaEmbeddings(model=EMBEDDING_MODEL)


def open_index(collection_name: str) -> Chroma:
    return Chroma(collection_name=collection_name, persist_directory=str(DATA_DIR), embedding_function=embedding_model)


def make_documents(passages: list[dict]) -> list[Document]:
    return [Document(page_content=p["chunk"], metadata={"filename": p["filename"], "page_number": p["page_number"], "source_id": i}) for i, p in enumerate(passages, 1)]


def index_pdf(path: str) -> dict:
    passages = read_pdf(path)
    if not passages:
        raise ValueError("No selectable text found in the PDF.")
    if len(passages) > 3000:
        raise ValueError("The PDF produces more than 3,000 passages.")

    documents = make_documents(passages)
    # Build a fresh collection before changing the active document.
    collection = f"pdf_{uuid.uuid4().hex}"
    index = open_index(collection)
    try:
        for start in range(0, len(documents), 32):
            batch = documents[start:start + 32]
            index.add_documents(batch, ids=[str(d.metadata["source_id"]) for d in batch])
        active = {"collection": collection, "filename": Path(path).name, "passages": len(documents), "embedding_model": EMBEDDING_MODEL}
        save_active(active)
    except Exception:
        index.delete_collection()
        raise
    return active


def save_active(active: dict) -> None:
    """replace the active collection in the local state database."""
    with sqlite3.connect(STATE_DB) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS active_source (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
            collection TEXT NOT NULL, filename TEXT NOT NULL,
            passages INTEGER NOT NULL, embedding_model TEXT NOT NULL
        )""")
        db.execute("""INSERT OR REPLACE INTO active_source
            (singleton, collection, filename, passages, embedding_model)
            VALUES (1, ?, ?, ?, ?)""",
            (active["collection"], active["filename"], active["passages"], active["embedding_model"]))


def active_index() -> tuple[Chroma, dict]:
    if not STATE_DB.exists():
        raise ValueError("Index a PDF before asking a question.")
    with sqlite3.connect(STATE_DB) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT collection, filename, passages, embedding_model FROM active_source WHERE singleton = 1").fetchone()
    if row is None:
        raise ValueError("Index a PDF before asking a question.")
    active = dict(row)
    if active["embedding_model"] != EMBEDDING_MODEL:
        raise RuntimeError("Embedding model changed; rebuild the index.")
    return open_index(active["collection"]), active
