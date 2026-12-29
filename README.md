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

## Evaluation & Regression Suite (P4)

Evaluated all three retrieval modes (`dense`, `hybrid`, `hybrid_rerank`) against a 15-question golden dataset (`eval_set.json`) using **Context Recall@4**, **MRR**, and **LLM-as-a-Judge** (`amazon.nova-lite-v1:0`) with `pytest` quality gates.

| Retrieval Mode | Recall@4 | MRR | Faithfulness (1–5) | Relevance (1–5) |
| --- | --- | --- | --- | --- |
| `dense` | **100.0%** | **1.000** | **4.80** | **4.87** |
| `hybrid` | **100.0%** | **1.000** | 4.67 | 4.67 |
| `hybrid_rerank` | **100.0%** | 0.967 | 4.67 | 4.73 |

### Key Engineering Findings
- **Benchmark saturation:** On 3 concise docs with filename-level Recall@4, dense vector search already hit 100% / MRR 1.0—proving why harder chunk/section-level evals and distractor docs matter before claiming reranking gains.
- **`q8` (reranker tie-break):** Dropped from rank `#1 → #2` in `hybrid_rerank`, accounting for the entire MRR dip (`1.000 → 0.967`) while keeping `5/5` Faithfulness and Relevance.
- **`q9` (`rank=1`, low faithfulness):** Showed why separating retrieval from generation matters—retrieval succeeded, pointing directly to generation/chunk inspection.
- **`q12` (source-doc ambiguity):** Judge caught a subtle phrasing ambiguity around SQS `maxReceiveCount` vs. DLQ in `aws_serverless_notes.md`.

### Run the Evaluation Suite
```bash
python run_eval.py         # Generates eval_report.md & eval_results.json
python inspect_results.py  # Inspects every non-perfect query without re-calling Bedrock
pytest -v                  # Enforces minimum Recall, MRR & Faithfulness thresholds
```

## Security Notes
No AWS credentials or local vector indexes (`chroma_db/`) are committed to this repository.
