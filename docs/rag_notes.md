# Production RAG Architecture Notes

## Why Chunking Matters
Fixed-size splitting cuts Markdown tables, code blocks, and policy exceptions in half. Use heading-aware chunking with section breadcrumbs so orphaned paragraphs keep their meaning. A practical default for technical documentation is 200 to 300 words per chunk with roughly 35 to 45 words of overlap.

## Embeddings and Vector Search
Amazon Titan Text Embeddings v2 outputs 1024-dimensional normalized vectors. Setting normalize to true ensures cosine similarity measures direction (meaning) rather than text length. Always use the exact same embedding model at ingestion time and query time.

## Hybrid Search and Reciprocal Rank Fusion
Hybrid search combines dense vector similarity with BM25 keyword search. Because cosine similarity (0 to 1) and BM25 scores live on different scales, Reciprocal Rank Fusion (RRF) merges them using rank position only: `1 / (k + rank)` with `k = 60`. Dense vectors capture paraphrased intent, while BM25 catches exact error codes like `ERR-429-THROTTLE`, SKUs, and AWS service names.

## Reranking Stage
A two-stage funnel pulls broad candidates first (top 12 dense + top 12 BM25 fused to 8), then uses a reranker to read the question and each passage side by side and select the best 4 chunks. This reduces "lost in the middle" failures and lowers input token costs for the final answer model.

## Grounded Generation and Refusal
Keep temperature low (0.0 to 0.15) for factual Q&A. Always number retrieved passages as [1], [2], [3] and instruct the model to cite inline and explicitly respond "I could not find that in the provided documents." when the context lacks the answer.