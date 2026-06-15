"""Streamlit application entry point."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import streamlit as st

from ingest import chunk_documents, load_uploaded_pdf
from retriever import create_vector_store, get_retriever, query_documents


def _source_label(source: Any) -> str:
    metadata = source.metadata
    file_name = metadata.get("file_name") or metadata.get("source") or "document"
    page_number = metadata.get("page_number")

    if page_number is None and isinstance(metadata.get("page"), int):
        page_number = metadata["page"] + 1

    if page_number is None:
        return str(file_name)

    return f"{file_name}, page {page_number}"


def _source_excerpt(text: str, max_length: int = 900) -> str:
    excerpt = " ".join(text.split())

    if len(excerpt) <= max_length:
        return excerpt

    return f"{excerpt[:max_length].rstrip()}..."


def _init_session_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("retriever", None)
    st.session_state.setdefault("vector_store", None)
    st.session_state.setdefault("chunk_count", 0)
    st.session_state.setdefault("processed_files", [])


def _clear_chat() -> None:
    st.session_state.messages = []


def _render_sources(sources: list[Any]) -> None:
    if not sources:
        return

    with st.expander("Sources"):
        for index, source in enumerate(sources, start=1):
            st.markdown(f"**{index}. {_source_label(source)}**")
            st.write(_source_excerpt(source.page_content))


def _process_uploads(uploaded_files: list[Any], k: int) -> None:
    if not uploaded_files:
        st.sidebar.warning("Select at least one PDF.")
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
        st.sidebar.error(str(exc))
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
        k = st.slider("Retrieved chunks", min_value=1, max_value=10, value=4)

        if st.button("Process Documents", disabled=not uploaded_files, use_container_width=True):
            _process_uploads(uploaded_files, k)

        if st.button("Clear Chat", use_container_width=True):
            _clear_chat()

        if st.session_state.chunk_count:
            st.metric("Chunks", st.session_state.chunk_count)
            st.caption(", ".join(st.session_state.processed_files))

    if st.session_state.vector_store is not None:
        st.session_state.retriever = get_retriever(st.session_state.vector_store, k=k)

    if st.session_state.retriever is None:
        st.info("Upload PDFs in the sidebar and process them to start.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_sources(message.get("sources", []))

    question = st.chat_input(
        "Ask a question about the uploaded PDFs",
        disabled=st.session_state.retriever is None,
    )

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
            message = str(exc)
            st.error(message)
            st.session_state.messages.append(
                {"role": "assistant", "content": message, "sources": []}
            )


if __name__ == "__main__":
    main()
