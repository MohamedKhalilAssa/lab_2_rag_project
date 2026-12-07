"""Local API for indexing PDFs, retrieving passages, and answering questions."""
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from pypdf import PdfReader

from src.embeddings import active_index, index_pdf

app = FastAPI(title="RAG Lab")
chat = ChatOllama(model="qwen3.5:2b", temperature=0, reasoning=False)
MAX_BYTES = 25 * 1024 * 1024


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=4, ge=1, le=20)
    mode: str = "dense"


def select_passages(query: Question) -> tuple[dict, list[dict]]:
    if not query.question.strip():
        raise HTTPException(422, "Question cannot be blank.")
    if query.mode != "dense":
        raise HTTPException(422, "Only dense retrieval is implemented.")
    try:
        index, active = active_index()
        documents = index.similarity_search(query.question, k=query.k)
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, f"Retrieval failed: {exc}") from exc
    return active, [{"id": d.metadata["source_id"], "filename": d.metadata["filename"], "page": d.metadata["page_number"], "excerpt": d.page_content} for d in documents]


@app.get("/status")
def status():
    try:
        _, active = active_index()
        return active
    except ValueError:
        return {"filename": None, "passages": 0}
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/index")
def index_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Choose a PDF file.")
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "PDF exceeds the 25 MiB limit.")
    with TemporaryDirectory() as directory:
        path = Path(directory) / filename
        path.write_bytes(content)
        try:
            if len(PdfReader(path).pages) > 500:
                raise HTTPException(413, "PDF exceeds the 500-page limit.")
            return index_pdf(str(path))
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(503, f"Indexing failed: {exc}") from exc


@app.post("/retrieve")
def retrieve(query: Question):
    active, passages = select_passages(query)
    return {"active_filename": active["filename"], "passages": passages}


@app.post("/ask")
def ask(query: Question):
    active, passages = select_passages(query)
    if not passages:
        return {"active_filename": active["filename"], "answer": "I don't know based on the available passages.", "passages": []}
    context = "\n\n".join(f'[{p["id"]}] (page {p["page"]}) {p["excerpt"]}' for p in passages)
    prompt = ("Answer the question using only the passages below. Cite the relevant passage IDs in square brackets, "
              "such as [1] and have the footnotes to tell us the name of the article and the spot (line or page....). If the passages do not support the answer, say you don't know based on the document. "
              "Do not invent sources.\n\n" + context + "\n\nQuestion: " + query.question)
    try:
        answer = chat.invoke(prompt).content
    except Exception as exc:
        raise HTTPException(503, f"Answer generation failed: {exc}") from exc
    return {"active_filename": active["filename"], "answer": answer, "passages": passages}
