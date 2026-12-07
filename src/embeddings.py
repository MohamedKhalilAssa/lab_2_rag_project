from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


embedding_model = OllamaEmbeddings(model="qwen3-embedding:0.6b")


def open_index() -> Chroma:
    """Open the local Chroma collection."""
    return Chroma(
        collection_name="lab_documents",
        persist_directory="chroma",
        embedding_function=embedding_model,
    )


def make_documents(passages: list[dict]) -> list[Document]:
    """Convert extracted passages into LangChain documents."""
    return [
        Document(
            page_content=passage["chunk"],
            metadata={
                "filename": passage["filename"],
                "page_number": passage["page_number"],
            },
        )
        for passage in passages
    ]
