from pathlib import Path

from pypdf import PdfReader

def chunks(text: str, size: int = 160, overlap: int = 32) -> list[str]:
    """Split text into overlapping word windows."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and 0 <= overlap < size")

    words = text.split()
    passages = []
    start = 0

    while start < len(words):
        end = start + size
        passages.append(" ".join(words[start:end]))

        if end >= len(words):
            break

        start += size - overlap

    return passages


def read_pdf(path: str) -> list[dict]:
    """Extract page passages from a PDF."""
    reader = PdfReader(path)
    filename = Path(path).name
    passages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        for chunk in chunks(text):
            passages.append({
                "chunk": chunk,
                "page_number": page_number,
                "filename": filename,
            })

    return passages
