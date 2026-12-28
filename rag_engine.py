import json
import re
import boto3
import chromadb
from rank_bm25 import BM25Okapi
from chunker import load_and_chunk_folder
from embeddings import get_embedding

TOKEN_RE = re.compile(r"[a-zA-Z0-9_.-]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


class LocalHybridRAG:
    def __init__(self, db_path: str = "./chroma_db", region: str = "us-east-1"):
        self.region = region
        self.bedrock = boto3.client("bedrock-runtime", region_name=region)
        self.chroma = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma.get_or_create_collection(
            name="knowledge_base",
            metadata={"hnsw:space": "cosine"},
        )
        self.docs_cache: list[dict] = []
        self.bm25: BM25Okapi | None = None
        self._refresh_bm25()

    def _refresh_bm25(self):
        stored = self.collection.get(include=["documents", "metadatas"])
        ids = stored.get("ids", [])
        docs = stored.get("documents", [])
        metas = stored.get("metadatas", [])
        self.docs_cache = [
            {
                "id": ids[i],
                "text": docs[i],
                "source": metas[i].get("source", "unknown"),
                "section": metas[i].get("section", "Section"),
            }
            for i in range(len(ids))
        ]
        if self.docs_cache:
            tokenized = [tokenize(d["text"]) for d in self.docs_cache]
            self.bm25 = BM25Okapi(tokenized)

    def ingest_folder(self, docs_dir: str = "docs") -> int:
        chunks = load_and_chunk_folder(docs_dir)
        if not chunks:
            return 0
        embeddings = [get_embedding(c["text"], region=self.region) for c in chunks]
        self.collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=embeddings,
            metadatas=[{"source": c["source"], "section": c["section"]} for c in chunks],
        )
        self._refresh_bm25()
        return len(chunks)

    def dense_search(self, query: str, top_k: int = 12) -> list[dict]:
        q_emb = get_embedding(query, region=self.region)
        res = self.collection.query(query_embeddings=[q_emb], n_results=min(top_k, len(self.docs_cache)))
        out = []
        for i, cid in enumerate(res["ids"][0]):
            out.append(
                {
                    "id": cid,
                    "text": res["documents"][0][i],
                    "source": res["metadatas"][0][i]["source"],
                    "section": res["metadatas"][0][i]["section"],
                    "dense_rank": i + 1,
                }
            )
        return out

    def bm25_search(self, query: str, top_k: int = 12) -> list[dict]:
        if not self.bm25 or not self.docs_cache:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [{**self.docs_cache[idx], "bm25_rank": r + 1} for r, (idx, score) in enumerate(ranked) if score > 0]

    @staticmethod
    def rrf_fuse(dense_hits: list[dict], bm25_hits: list[dict], k: int = 60, top_n: int = 8) -> list[dict]:
        """Reciprocal Rank Fusion combines rankings from dense + sparse search cleanly."""
        merged: dict[str, dict] = {}
        for rank, item in enumerate(dense_hits, start=1):
            entry = merged.setdefault(item["id"], {**item, "rrf_score": 0.0})
            entry["rrf_score"] += 1.0 / (k + rank)
        for rank, item in enumerate(bm25_hits, start=1):
            entry = merged.setdefault(item["id"], {**item, "rrf_score": 0.0})
            entry["rrf_score"] += 1.0 / (k + rank)
        return sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_n]

    def rerank_with_llm(self, query: str, candidates: list[dict], top_k: int = 4) -> list[dict]:
        """Lightweight listwise reranker using Nova Micro—returns ordered indices."""
        if len(candidates) <= top_k:
            return candidates
        preview = "\n\n".join(
            f"[{i}] {c['source']} > {c['section']}: {c['text'][:420]}"
            for i, c in enumerate(candidates)
        )
        prompt = (
            f"Question: {query}\n\n"
            f"Rank the {top_k} MOST relevant passages for answering the question.\n"
            f"Return ONLY a JSON array of integer indices, e.g. [2, 0, 4, 1].\n\n{preview}"
        )
        resp = self.bedrock.converse(
            modelId="amazon.nova-micro-v1:0",
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 80, "temperature": 0.0},
        )
        raw = resp["output"]["message"]["content"][0]["text"]
        try:
            match = re.search(r"\[[0-9,\s]+\]", raw)
            indices = json.loads(match.group(0)) if match else list(range(top_k))
            ordered = [candidates[i] for i in indices if 0 <= i < len(candidates)]
            return ordered[:top_k] if ordered else candidates[:top_k]
        except Exception:
            return candidates[:top_k]

    def retrieve(self, query: str, mode: str = "hybrid_rerank", top_k: int = 4) -> list[dict]:
        if not self.docs_cache:
            return []
        if mode == "dense":
            return self.dense_search(query, top_k=top_k)
        dense = self.dense_search(query, top_k=12)
        bm25 = self.bm25_search(query, top_k=12)
        fused = self.rrf_fuse(dense, bm25, top_n=8)
        if mode == "hybrid":
            return fused[:top_k]
        return self.rerank_with_llm(query, fused, top_k=top_k)

    def answer(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        model_id: str = "amazon.nova-micro-v1:0",
        top_k: int = 4,
    ) -> dict:
        chunks = self.retrieve(query, mode=mode, top_k=top_k)
        context = "\n\n---\n\n".join(
            f"[{i + 1}] ({c['source']} > {c['section']})\n{c['text']}"
            for i, c in enumerate(chunks)
        )
        system = (
            "You are a grounded technical assistant. Answer ONLY using the numbered sources. "
            "Cite every factual claim inline using [1], [2], etc. "
            "If the sources do not contain the answer, respond: 'I could not find that in the provided documents.'"
        )
        resp = self.bedrock.converse(
            modelId=model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": f"Sources:\n{context}\n\nQuestion: {query}"}]}],
            inferenceConfig={"maxTokens": 600, "temperature": 0.1},
        )
        text = resp["output"]["message"]["content"][0]["text"]
        return {
            "answer": text,
            "chunks": chunks,
            "usage": resp.get("usage", {}),
            "mode": mode,
        }