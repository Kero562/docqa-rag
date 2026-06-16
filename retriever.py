"""Embedding, vector store, and query utilities."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIRECTORY,
    EMBEDDING_MODEL,
    LLM_MODEL,
    require_openai_api_key,
)
from ingest import chunk_documents, load_pdf


QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions using only the provided context. "
            "Cite page numbers from the context when they support your answer. "
            "If the context does not contain enough information, say "
            "\"I don't have enough information.\"",
        ),
        (
            "human",
            "Question:\n{question}\n\nContext:\n{context}",
        ),
    ]
)


def _build_embeddings() -> OpenAIEmbeddings:
    """Create the embedding client."""
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=require_openai_api_key(),
    )


def _build_llm() -> ChatOpenAI:
    """Create the chat model client."""
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
        api_key=require_openai_api_key(),
    )


def _non_empty_chunks(chunks: Sequence[Document]) -> list[Document]:
    """Return chunks that contain searchable text."""
    filtered = [chunk for chunk in chunks if chunk.page_content.strip()]

    if not filtered:
        raise ValueError("No non-empty text chunks were provided.")

    return filtered


def _source_label(document: Document) -> str:
    """Return a readable source label for citations."""
    metadata = document.metadata
    file_name = metadata.get("file_name") or metadata.get("source") or "document"
    page_number = metadata.get("page_number")

    if page_number is None and isinstance(metadata.get("page"), int):
        page_number = metadata["page"] + 1

    if page_number is None:
        return str(file_name)

    return f"{file_name}, page {page_number}"


def _format_context(documents: Sequence[Document]) -> str:
    """Format retrieved documents for the answer prompt."""
    return "\n\n".join(
        f"[Source {index}: {_source_label(document)}]\n{document.page_content.strip()}"
        for index, document in enumerate(documents, start=1)
    )


def create_vector_store(
    chunks: Sequence[Document],
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_directory: str = CHROMA_PERSIST_DIRECTORY,
) -> Chroma:
    """Embed chunks and store them in a persistent Chroma collection."""
    if not collection_name.strip():
        raise ValueError("collection_name cannot be empty.")

    documents = _non_empty_chunks(chunks)

    try:
        return Chroma.from_documents(
            documents=list(documents),
            embedding=_build_embeddings(),
            collection_name=collection_name,
            persist_directory=persist_directory,
        )
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            "Unable to create the vector index. Check your API key, network connection, "
            "and document content."
        ) from exc


def get_retriever(vector_store: Chroma, k: int = 4) -> VectorStoreRetriever:
    """Create a retriever that returns the top matching chunks."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    return vector_store.as_retriever(search_kwargs={"k": k})


def query_documents(
    question: str,
    retriever: VectorStoreRetriever,
) -> tuple[str, list[Document]]:
    """Answer a question with retrieved source documents."""
    cleaned_question = question.strip()

    if not cleaned_question:
        raise ValueError("question cannot be empty.")

    if retriever is None:
        raise ValueError("Process documents before asking questions.")

    try:
        source_documents = list(retriever.invoke(cleaned_question))
    except Exception as exc:
        raise RuntimeError("Unable to search the indexed documents.") from exc

    if not source_documents:
        return "I don't have enough information.", []

    prompt_value = QA_PROMPT.invoke(
        {
            "question": cleaned_question,
            "context": _format_context(source_documents),
        }
    )
    try:
        response = _build_llm().invoke(prompt_value)
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            "Unable to generate an answer. Check your API key and network connection."
        ) from exc

    return str(response.content).strip(), source_documents


def main() -> None:
    """Run a retrieval check from the command line."""
    parser = argparse.ArgumentParser(description="Index a PDF and ask a question.")
    parser.add_argument("pdf_path", help="Path to a PDF file.")
    parser.add_argument("question", help="Question to ask about the PDF.")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve.")
    args = parser.parse_args()

    documents = load_pdf(args.pdf_path)
    chunks = chunk_documents(documents)
    collection_name = f"{CHROMA_COLLECTION_NAME}_{Path(args.pdf_path).stem}".replace("-", "_")
    vector_store = create_vector_store(chunks, collection_name=collection_name)
    retriever = get_retriever(vector_store, k=args.k)
    answer, sources = query_documents(args.question, retriever)

    print(answer)
    print()
    print("Sources:")
    for source in sources:
        print(f"- {_source_label(source)}")


if __name__ == "__main__":
    main()
