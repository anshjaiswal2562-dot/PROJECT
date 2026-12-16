"""RAG pipeline: document extraction, chunking, OpenAI embeddings, and vector store."""

from __future__ import annotations

import io
from typing import BinaryIO

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """Extract plain text from an uploaded PDF or TXT/MD file."""
    lower_name = filename.lower()
    if lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
    elif lower_name.endswith((".txt", ".md")):
        text = file_bytes.decode("utf-8", errors="replace").strip()
    else:
        raise ValueError(f"Unsupported file format '{filename}'. Please upload a PDF or TXT file.")

    if not text:
        raise ValueError("No readable text could be extracted from the uploaded file.")
    return text


def extract_text_from_file(file_obj: BinaryIO, filename: str) -> str:
    """Read a file-like object and extract its text content."""
    return extract_text_from_bytes(file_obj.read(), filename)


class ResumeVectorStore:
    """Manages vector indexing and semantic retrieval for a resume."""

    def __init__(
        self,
        api_key: str,
        embedding_model: str = "text-embedding-3-small",
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required to build the vector store.")
        self.embeddings = OpenAIEmbeddings(model=embedding_model, api_key=api_key)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._vectorstore: InMemoryVectorStore | None = None
        self.chunks: list[str] = []

    def index_text(self, text: str) -> int:
        """Split resume text into chunks and index them in the vector store. Returns chunk count."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Cannot index empty resume text.")
        self.chunks = self.splitter.split_text(cleaned)
        metadatas = [{"chunk_id": idx, "source": "resume"} for idx in range(len(self.chunks))]
        self._vectorstore = InMemoryVectorStore.from_texts(
            texts=self.chunks,
            embedding=self.embeddings,
            metadatas=metadatas,
        )
        return len(self.chunks)

    def search(self, query: str, k: int = 4) -> list[dict[str, str | float]]:
        """Retrieve top-k relevant resume chunks for a semantic query."""
        if self._vectorstore is None:
            raise RuntimeError("Resume has not been indexed yet.")
        results = self._vectorstore.similarity_search_with_score(query, k=k)
        return [
            {
                "content": doc.page_content,
                "chunk_id": doc.metadata.get("chunk_id", -1),
                "score": round(float(score), 4),
            }
            for doc, score in results
        ]
