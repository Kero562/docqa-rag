# DocQA RAG

A document Q&A system powered by Retrieval-Augmented Generation (RAG).

This project will let users upload PDFs, chunk and embed their contents, store
the chunks in ChromaDB, and ask cited questions through a Streamlit chat
interface.

## Project Structure

The repository includes the base Streamlit entry point, configuration loading,
dependency list, and module boundaries for ingestion and retrieval.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your OpenAI API key to `.env`:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Run

```powershell
streamlit run app.py
```
