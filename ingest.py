"""Document loading and chunking utilities."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Iterable, Protocol

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE


class UploadedFile(Protocol):
    """File-like object returned by upload widgets."""

    name: str

    def getbuffer(self) -> memoryview:
        """Return the uploaded file contents without changing stream position."""
        ...


def _validate_pdf_path(file_path: str | Path) -> Path:
    """Return a validated PDF path."""
    path = Path(file_path).expanduser()

    if not path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a PDF file, received a directory: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, received: {path.name}")

    return path


def _metadata_for_source(metadata: dict, source_name: str) -> dict:
    """Normalize source metadata used by citations."""
    normalized = dict(metadata)
    page = normalized.get("page")

    normalized["source"] = source_name
    normalized["file_name"] = source_name

    if isinstance(page, int):
        normalized["page_number"] = page + 1

    return normalized


def _apply_source_metadata(documents: Iterable[Document], source_name: str) -> list[Document]:
    """Attach consistent source metadata to loaded pages."""
    return [
        Document(
            page_content=document.page_content,
            metadata=_metadata_for_source(document.metadata, source_name),
        )
        for document in documents
    ]


def _load_pdf_pages(path: Path, source_name: str) -> list[Document]:
    """Load readable pages from a PDF path."""
    try:
        from langchain_community.document_loaders import PyPDFLoader

        documents = PyPDFLoader(str(path)).load()
    except ImportError as exc:
        raise RuntimeError(
            "PDF loading dependencies are not installed. Run pip install -r requirements.txt."
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"Unable to read {source_name}. The file may be encrypted, corrupted, or unsupported."
        ) from exc

    if not documents:
        raise ValueError(f"No readable pages found in PDF file: {source_name}")

    if not any(document.page_content.strip() for document in documents):
        raise ValueError(
            f"No extractable text found in {source_name}. Scanned PDFs may need OCR first."
        )

    return _apply_source_metadata(documents, source_name)


def load_pdf(file_path: str) -> list[Document]:
    """Load pages from a PDF file."""
    path = _validate_pdf_path(file_path)

    return _load_pdf_pages(path, path.name)


def load_uploaded_pdf(uploaded_file: UploadedFile) -> list[Document]:
    """Load pages from an uploaded PDF file."""
    file_name = Path(getattr(uploaded_file, "name", "uploaded.pdf")).name

    if Path(file_name).suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf upload, received: {file_name}")

    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(uploaded_file.getbuffer())

        return _load_pdf_pages(temp_path, file_name)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def chunk_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into overlapping text chunks."""
    if not documents:
        raise ValueError("No documents were provided for chunking.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were created from the provided documents.")

    return chunks


def _preview_text(text: str, max_length: int = 500) -> str:
    """Return a compact preview of extracted text."""
    collapsed = " ".join(text.split())

    if len(collapsed) <= max_length:
        return collapsed

    return f"{collapsed[:max_length].rstrip()}..."


def main() -> None:
    """Run a quick ingestion check from the command line."""
    parser = argparse.ArgumentParser(description="Load and chunk a PDF file.")
    parser.add_argument("pdf_path", help="Path to a PDF file.")
    args = parser.parse_args()

    documents = load_pdf(args.pdf_path)
    chunks = chunk_documents(documents)

    print(f"Loaded pages: {len(documents)}")
    print(f"Created chunks: {len(chunks)}")

    sample = chunks[0]
    print(f"Sample metadata: {sample.metadata}")
    print(f"Sample text: {_preview_text(sample.page_content)}")


if __name__ == "__main__":
    main()
