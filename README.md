# DocQA RAG

Upload PDFs, ask questions, and get grounded answers with page-level citations.

DocQA RAG is a local Streamlit application that turns PDF documents into a
searchable knowledge base. It loads documents, splits them into citation-ready
chunks, embeds them with OpenAI embeddings, stores them in ChromaDB, and uses a
chat model to answer questions only from retrieved context.

## Highlights

| Capability | What it does |
| --- | --- |
| PDF ingestion | Loads local and uploaded PDFs with page metadata preserved. |
| Smart chunking | Splits text with configurable chunk size and overlap. |
| Vector search | Stores embeddings in a persistent ChromaDB collection. |
| Cited answers | Returns answers with source pages and retrieved excerpts. |
| Streamlit chat | Provides upload, processing, chat history, and source review. |
| Guardrails | Handles missing API keys, corrupt PDFs, empty PDFs, and no-context answers. |

## Architecture

```mermaid
flowchart LR
    A[PDF upload] --> B[Load pages]
    B --> C[Chunk text]
    C --> D[Embed chunks]
    D --> E[(ChromaDB)]
    F[Question] --> G[Retrieve top-k chunks]
    E --> G
    G --> H[Build grounded prompt]
    H --> I[OpenAI chat model]
    I --> J[Answer with citations]
```

## How It Works

1. Upload one or more PDFs in the Streamlit sidebar.
2. The app extracts text page by page and preserves source metadata.
3. Documents are split into overlapping chunks for better retrieval.
4. Chunks are embedded with `text-embedding-3-small`.
5. ChromaDB stores the embedded chunks locally.
6. Questions retrieve the most relevant chunks.
7. The chat model answers using only retrieved context and cites source pages.

## Tech Stack

| Layer | Tools |
| --- | --- |
| App | Streamlit |
| Orchestration | LangChain |
| PDF loading | PyPDF via LangChain loaders |
| Chunking | LangChain text splitters |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | ChromaDB with `langchain-chroma` |
| Answering | OpenAI `gpt-4o-mini` |
| Configuration | `python-dotenv` |

## Setup

These commands assume Windows PowerShell from the project root.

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

Optional settings:

```env
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o-mini
CHROMA_PERSIST_DIRECTORY=./chroma_db
CHROMA_COLLECTION_NAME=docqa
```

## Run

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the local Streamlit URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Usage

1. Select one or more PDFs in the sidebar.
2. Choose how many chunks to retrieve for each question.
3. Click `Process Documents`.
4. Ask a question in the chat input.
5. Open `Sources` below an answer to review retrieved excerpts.
6. Use `Clear Chat` to reset the conversation without reprocessing documents.

Example questions:

```text
Summarize the key points.
What dates or deadlines matter?
What requirements are listed?
What evidence supports the conclusion?
```

## Command-Line Checks

Run a quick ingestion check against a local PDF:

```powershell
.\.venv\Scripts\python.exe ingest.py path\to\document.pdf
```

Run a retrieval check with a question:

```powershell
.\.venv\Scripts\python.exe retriever.py path\to\document.pdf "What is this document about?"
```

Validate the current environment:

```powershell
.\.venv\Scripts\python.exe -m py_compile app.py config.py ingest.py retriever.py
.\.venv\Scripts\python.exe -m pip check
```

## Troubleshooting

| Issue | Fix |
| --- | --- |
| Missing API key | Add `OPENAI_API_KEY` to `.env`, then restart Streamlit. |
| Empty or scanned PDFs | Use a text-based PDF or run OCR before uploading. |
| Corrupt or encrypted PDFs | Export or unlock the PDF, then upload the new copy. |
| No useful answer | Ask a narrower question or increase retrieved chunks. |
| Dependency errors | Reactivate `.venv` and run `pip install -r requirements.txt`. |
| Stale index behavior | Reprocess the uploaded documents from the sidebar. |

## License

This project is licensed under the terms in [LICENSE](LICENSE).
