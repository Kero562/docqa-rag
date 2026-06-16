"""Streamlit application entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.documents import Document
import streamlit as st

from config import require_openai_api_key
from ingest import chunk_documents, load_uploaded_pdf
from retriever import create_vector_store, get_retriever, query_documents


def _source_label(source: Document) -> str:
    """Return a readable source label for retrieved content."""
    metadata = source.metadata
    file_name = metadata.get("file_name") or metadata.get("source") or "document"
    page_number = metadata.get("page_number")

    if page_number is None and isinstance(metadata.get("page"), int):
        page_number = metadata["page"] + 1

    if page_number is None:
        return str(file_name)

    return f"{file_name}, page {page_number}"


def _source_excerpt(text: str, max_length: int = 900) -> str:
    """Return a compact source excerpt."""
    excerpt = " ".join(text.split())

    if len(excerpt) <= max_length:
        return excerpt

    return f"{excerpt[:max_length].rstrip()}..."


def _init_session_state() -> None:
    """Initialize state used across Streamlit reruns."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("retriever", None)
    st.session_state.setdefault("vector_store", None)
    st.session_state.setdefault("chunk_count", 0)
    st.session_state.setdefault("processed_files", [])
    st.session_state.setdefault("pending_question", None)


def _clear_chat() -> None:
    """Clear the current chat transcript."""
    st.session_state.messages = []
    st.session_state.pending_question = None


def _friendly_error_message(exc: Exception) -> str:
    """Return a user-facing error message."""
    message = str(exc).strip()

    if "OPENAI_API_KEY" in message:
        return "Add your OpenAI API key to .env, restart the app, and try again."

    if not message:
        return "Something went wrong. Try again with a different PDF or question."

    return message


def _invalid_upload_names(uploaded_files: list[Any] | None) -> list[str]:
    """Return uploaded file names that are not PDFs."""
    if not uploaded_files:
        return []

    return [
        uploaded_file.name
        for uploaded_file in uploaded_files
        if Path(uploaded_file.name).suffix.lower() != ".pdf"
    ]


def _sample_questions(file_names: list[str]) -> list[str]:
    """Suggest questions based on processed file names."""
    names = " ".join(file_names).lower()

    if any(term in names for term in ("resume", "cv")):
        return [
            "What experience is most relevant?",
            "What skills are mentioned most often?",
            "What roles or projects stand out?",
        ]

    if any(term in names for term in ("invoice", "receipt", "statement")):
        return [
            "What amount is due?",
            "What are the key dates?",
            "Who are the parties listed?",
        ]

    if any(term in names for term in ("contract", "agreement", "policy")):
        return [
            "What are the main obligations?",
            "What dates or deadlines matter?",
            "Are there termination or renewal terms?",
        ]

    if any(term in names for term in ("report", "paper", "study", "research")):
        return [
            "What are the main findings?",
            "What evidence supports the conclusion?",
            "What risks or limitations are mentioned?",
        ]

    if any(term in names for term in ("manual", "guide", "handbook")):
        return [
            "What are the required steps?",
            "What warnings or limitations are listed?",
            "What should I do first?",
        ]

    return [
        "Summarize the key points.",
        "What names, dates, or requirements matter?",
        "What should I review next?",
    ]


def _queue_sample_question(question: str) -> None:
    """Queue a sample question for the chat flow."""
    st.session_state.pending_question = question


def _render_sample_questions(file_names: list[str], disabled: bool) -> None:
    """Render sidebar sample question buttons."""
    st.subheader("Sample Questions")

    for index, question in enumerate(_sample_questions(file_names), start=1):
        if st.button(
            question,
            disabled=disabled,
            key=f"sample_question_{index}",
            use_container_width=True,
        ):
            _queue_sample_question(question)


def _render_sources(sources: list[Document]) -> None:
    """Render retrieved source excerpts."""
    if not sources:
        return

    with st.expander("Sources"):
        for index, source in enumerate(sources, start=1):
            st.markdown(f"**{index}. {_source_label(source)}**")
            st.write(_source_excerpt(source.page_content))


def _process_uploads(uploaded_files: list[Any], k: int) -> None:
    """Load, chunk, embed, and store uploaded PDFs."""
    if not uploaded_files:
        st.sidebar.warning("Select at least one PDF.")
        return

    invalid_names = _invalid_upload_names(uploaded_files)
    if invalid_names:
        st.sidebar.error(f"Only PDF files can be processed: {', '.join(invalid_names)}")
        return

    try:
        require_openai_api_key()
    except RuntimeError as exc:
        st.sidebar.error(_friendly_error_message(exc))
        return

    progress = st.sidebar.progress(0)
    status = st.sidebar.empty()

    try:
        documents = []

        for index, uploaded_file in enumerate(uploaded_files, start=1):
            status.write(f"Reading {uploaded_file.name}")
            documents.extend(load_uploaded_pdf(uploaded_file))
            progress.progress(index / (len(uploaded_files) + 2))

        status.write("Chunking documents")
        chunks = chunk_documents(documents)
        progress.progress((len(uploaded_files) + 1) / (len(uploaded_files) + 2))

        status.write("Building vector index")
        collection_name = f"docqa_{uuid4().hex}"
        vector_store = create_vector_store(chunks, collection_name=collection_name)

        st.session_state.vector_store = vector_store
        st.session_state.retriever = get_retriever(vector_store, k=k)
        st.session_state.chunk_count = len(chunks)
        st.session_state.processed_files = [
            uploaded_file.name for uploaded_file in uploaded_files
        ]
        st.session_state.messages = []

        progress.progress(1.0)
        status.success(f"Processed {len(chunks)} chunks.")
    except Exception as exc:
        st.session_state.retriever = None
        st.session_state.vector_store = None
        st.session_state.chunk_count = 0
        st.session_state.processed_files = []
        st.sidebar.error(_friendly_error_message(exc))
    finally:
        progress.empty()


def main() -> None:
    """Render the Streamlit application shell."""
    st.set_page_config(page_title="DocQA RAG", layout="wide", page_icon=":page_facing_up:")
    _init_session_state()

    st.title("DocQA RAG")

    with st.sidebar:
        uploaded_files = st.file_uploader(
            "PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )
        invalid_names = _invalid_upload_names(uploaded_files)
        if invalid_names:
            st.warning(f"Only PDF files can be processed: {', '.join(invalid_names)}")

        k = st.slider("Retrieved chunks", min_value=1, max_value=10, value=4)

        process_disabled = not uploaded_files or bool(invalid_names)
        if st.button(
            "Process Documents",
            disabled=process_disabled,
            use_container_width=True,
        ):
            _process_uploads(uploaded_files, k)

        if st.button("Clear Chat", use_container_width=True):
            _clear_chat()

        if st.session_state.chunk_count:
            st.metric("Chunks", st.session_state.chunk_count)
            st.caption(", ".join(st.session_state.processed_files))

        file_names = st.session_state.processed_files or [
            uploaded_file.name for uploaded_file in uploaded_files or []
        ]
        _render_sample_questions(file_names, disabled=st.session_state.retriever is None)

    if st.session_state.vector_store is not None:
        st.session_state.retriever = get_retriever(st.session_state.vector_store, k=k)

    if st.session_state.retriever is None:
        st.info("Upload PDFs in the sidebar and process them to start.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_sources(message.get("sources", []))

    typed_question = st.chat_input(
        "Ask a question about the uploaded PDFs",
        disabled=st.session_state.retriever is None,
    )
    question = st.session_state.pending_question or typed_question
    st.session_state.pending_question = None

    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents"):
                answer, sources = query_documents(question, st.session_state.retriever)

            st.markdown(answer)
            _render_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as exc:
            message = _friendly_error_message(exc)
            st.error(message)
            st.session_state.messages.append(
                {"role": "assistant", "content": message, "sources": []}
            )


if __name__ == "__main__":
    main()
