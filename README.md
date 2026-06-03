# Enterprise Agentic RAG Intelligence Matrix

An advanced, production-grade Retrieval-Augmented Generation (RAG) engine featuring persistent vector space local indexing, dynamic semantic text chunking, and an autonomous self-correcting agent evaluation loop to systematically eliminate LLM hallucinations.

## 📊 System Architecture & Workflow

1. **Ingestion Pipeline:** Messy PDF data is parsed natively using `PyMuPDF`. Text streams are partitioned dynamically using a semantic overlapping chunk strategy (`RecursiveCharacterTextSplitter`) to safeguard context boundaries.
2. **Vector Space Indexing:** Extracted blocks are converted into high-dimensional dense vector embeddings using the `all-MiniLM-L6-v2` transformer model and indexed onto a local disk-backed structural storage schema using `Qdrant`.
3. **Agentic Critic Reflection:** User queries run through a specialized dual-stage invocation pattern. An isolated AI Critic Agent reads the database context and verifies explicit alignment before generation, catching missing parameters and throwing real-time telemetry warning logs.
4. **Fault-Tolerant Generation Layer:** If context alignment is verified, the data passes to a `gemini-2.5-flash` generation core. Both cloud connection layers are wrapped in robust network retry architectures to elegantly survive remote server load drops (503 exceptions).

## 🛠️ Deep Tech Stack

* **Orchestration & UI:** Streamlit Core
* **Generative Core & Agent Logic:** Google GenAI SDK (`gemini-2.5-flash`)
* **Vector Database (Disk-Persistent Store):** Qdrant Store Matrix
* **Embedding Model (Local Transformer):** HuggingFace `all-MiniLM-L6-v2`
* **Data Parsing & Chunking Engine:** PyMuPDF (`fitz`) & LangChain Text Splitters

## 📂 Project Repository Structure

```text
Agentic_RAG_Intelligence_Engine/
│
├── qdrant_storage/          # Disk-persistent vector database data directories
├── .streamlit/
│   └── secrets.toml         # Cryptographic environment configuration (API Keys)
├── dashboard.py             # Flagship Streamlit interface and application core
├── ingest_data.py           # Backend verification extraction script
├── query_agent.py           # Terminal-isolated agentic reflection testing harness
├── .gitignore               # Strict environment leak protection protocols
└── requirements.txt         # Automated production environment package dependencies