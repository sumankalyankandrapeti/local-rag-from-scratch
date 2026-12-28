# Local-First RAG Pipeline from Scratch

A transparent, zero-framework **Retrieval-Augmented Generation (RAG)** pipeline built with **Python**, **Amazon Bedrock (Titan Embed v2 + Nova)**, **ChromaDB**, **BM25**, and **Streamlit**.

## Features
- **Heading-aware chunking** with section breadcrumbs and configurable word overlap
- **Hybrid retrieval**: Dense vector search (`ChromaDB` + `Titan Embed v2`) + sparse keyword search (`BM25`)
- **Reciprocal Rank Fusion (RRF)** to merge dense and keyword rankings
- **Listwise LLM reranking** to surface the top 4 most relevant passages
- **Grounded generation** with inline `[1]`, `[2]` citations and explicit refusal when unsupported
- **Streamlit UI** with live toggle between `dense`, `hybrid`, and `hybrid_rerank` modes + inspectable chunks

## Architecture
`Docs (MD/PDF)` → `Heading-Aware Chunker` → `Titan Embed v2` → `ChromaDB + BM25` → `RRF Fusion` → `LLM Reranker` → `Bedrock Converse API (Citations)`

## Run Locally
```bash
git clone https://github.com/sumankalyankandrapeti/local-rag-from-scratch.git
cd local-rag-from-scratch
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
Click **Re-index docs/ folder** in the sidebar, then ask questions grounded in your docs.

![Demo](docs/demo.png)

## Security Notes
No AWS credentials or local vector indexes (`chroma_db/`) are committed to this repository.
