# 04 — Vector Stores with ChromaDB

This module covers how to store, retrieve, update, and delete document embeddings using **ChromaDB** and **LangChain**. It is the fourth step in the Advanced RAG series and bridges the gap between raw text splitting and full retrieval-augmented generation pipelines.

---

## What

Three focused Jupyter notebooks that teach ChromaDB vector store operations:

| Notebook | Topic |
|---|---|
| `chromadb_crud_operations.ipynb` | Full CRUD lifecycle on a local Chroma collection |
| `chromadb_pdf_pipeline.ipynb` | End-to-end pipeline: PDF → chunks → embeddings → retrieval |
| `chromadb_load_existing_db.ipynb` | Reconnect to a persisted Chroma database and inspect its contents |

**Core concepts demonstrated:**

- Creating a persistent ChromaDB collection via LangChain
- Embedding text with OpenAI `text-embedding-3-small`
- Adding, reading, updating, and deleting `Document` objects by ID
- Similarity search and similarity search with relevance scores
- Loading a PDF, splitting it into chunks, and indexing those chunks
- Reconnecting to an on-disk Chroma database across sessions

---

## Why

A vector store is the memory layer of any RAG system. Without it:

- A language model has no access to your private documents at query time
- Semantic search over large corpora is impossible at scale
- Retrieved context cannot be kept fresh (no update/delete)

ChromaDB is used here because it runs **locally with zero infrastructure**, persists data to disk between notebook runs, and integrates natively with LangChain. Understanding CRUD operations at this level is essential before moving to production vector stores (Pinecone, Weaviate, pgvector, etc.).

---

## How

### Prerequisites

1. **Python 3.12+** and the dependencies from `pyproject.toml` or `requirements.txt`.
2. An **OpenAI API key** stored in a `.env` file at the project root:
   ```
   OPENAI_API_KEY=sk-...
   ```
3. A PDF document placed at `documents/beyond-chatbots-ai-agents-next-real-shift.pdf` (required only for the PDF pipeline notebook).

### Installation

```bash
# From the 04_vector_stores directory
pip install -e .
# or
pip install -r requirements.txt
```

### Notebook Walkthrough

#### 1. `chromadb_crud_operations.ipynb` — CRUD Operations

Demonstrates every data-management operation against a local Chroma store.

```
Step 1  Set up paths → resolve project root, load .env
Step 2  Create vector store → OpenAIEmbeddings + Chroma(persist_directory=...)
Step 3  INSERT → build 10 Document objects (topics: AI, RAG, LLM, Cricket)
                  add_documents() triggers embedding + storage
Step 4  READ   → get() returns raw Chroma records (ids, documents, metadatas, embeddings)
                  get_by_ids() returns LangChain Document objects
Step 5  SEARCH → similarity_search(query, k=3)
                  similarity_search_with_score(query, k=4)
Step 6  UPDATE → update_documents(ids=[...], documents=[...]) replaces content + re-embeds
Step 7  DELETE → delete(ids=[...]) removes documents by ID
```

#### 2. `chromadb_pdf_pipeline.ipynb` — PDF to Chroma Pipeline

A real-world ingestion and retrieval pipeline.

```
Step 1  Configure paths → pdf_path, persist_directory, collection_name
Step 2  Load API key → dotenv
Step 3  Load PDF → PyPDFLoader.load() → list of page-level Documents
Step 4  Split → RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
Step 5  Store → Chroma.from_documents(chunked_docs, embeddings, ...)
Step 6  Retrieve → similarity_search(query, k=3)
                    similarity_search_with_score(query, k=2) → returns (doc, float) pairs
```

> The `chunk_size=300` / `chunk_overlap=50` settings are intentionally small for demonstration. Increase them for production documents.

#### 3. `chromadb_load_existing_db.ipynb` — Load Existing Database

Shows that ChromaDB persists data on disk and can be reconnected without re-embedding.

```
Step 1  Point Chroma at the SAME persist_directory and collection_name used in notebook 1
Step 2  Connect → Chroma(collection_name=..., embedding_function=..., persist_directory=...)
Step 3  Inspect → get(include=["embeddings", "metadatas", "documents"])
                   stored_records["embeddings"].shape  # (n_docs, embedding_dim)
Step 4  Print all stored documents with metadata
```

---

## Project Structure

```
04_vector_stores/
├── documents/                          # Drop PDF files here
│   └── beyond-chatbots-ai-agents-...  # Required for pdf_pipeline notebook
├── notebooks/
│   ├── chromadb_crud_operations.ipynb
│   ├── chromadb_load_existing_db.ipynb
│   ├── chromadb_pdf_pipeline.ipynb
│   └── chroma_langchain_db/            # Auto-created: persisted Chroma data
├── .env                                # Not committed — add OPENAI_API_KEY here
├── .gitignore
├── pyproject.toml
└── requirements.txt
```

---

## Key Dependencies

| Package | Purpose |
|---|---|
| `chromadb` | Local vector database engine |
| `langchain-chroma` | LangChain integration for ChromaDB |
| `langchain-openai` | OpenAI embeddings and LLM wrappers |
| `langchain-community` | `PyPDFLoader` and other document loaders |
| `langchain-text-splitters` | `RecursiveCharacterTextSplitter` |
| `pypdf` | PDF parsing backend |
| `python-dotenv` | Load `OPENAI_API_KEY` from `.env` |

---

## Recommended Run Order

```
1. chromadb_crud_operations.ipynb   ← creates the persisted collection
2. chromadb_load_existing_db.ipynb  ← reads that same collection
3. chromadb_pdf_pipeline.ipynb      ← independent; creates its own collection
```
