"""Streamlit application entry point."""

import streamlit as st


def main() -> None:
    """Render the Streamlit application shell."""
    st.set_page_config(page_title="DocQA RAG", layout="wide", page_icon=":page_facing_up:")
    st.title("DocQA RAG")
    st.info("Document upload and Q&A tools are being prepared.")


if __name__ == "__main__":
    main()
