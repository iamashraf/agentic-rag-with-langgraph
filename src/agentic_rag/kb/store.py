from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings


def open_store(chroma_dir: Path, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name="analyst_kb",
        embedding_function=embeddings,
        persist_directory=str(chroma_dir),
    )
