import json
import statistics
from pathlib import Path
from rag_engine import LocalHybridRAG
from judge import score_answer


def evaluate_mode(rag: LocalHybridRAG, dataset: list[dict], mode: str, top_k: int = 4) -> dict:
    recalls, mrrs, faith_scores, rel_scores = [], [], [], []
    details = []

    for row in dataset:
        res = rag.answer(row["question"], mode=mode, top_k=top_k)
        chunks = res["chunks"]
        sources = [c["source"] for c in chunks]

        # Retrieval Recall@K + MRR
        hit_rank = next((i + 1 for i, s in enumerate(sources) if s == row["expected_source"]), None)
        recalls.append(1.0 if hit_rank else 0.0)
        mrrs.append(1.0 / hit_rank if hit_rank else 0.0)

        # Generation Faithfulness + Relevance via LLM Judge
        ctx = "\n\n".join(c["text"] for c in chunks)
        judged = score_answer(
            question=row["question"],
            context_text=ctx,
            generated_answer=res["answer"],
            reference_answer=row["reference_answer"],
        )
        faith_scores.append(judged["faithfulness"])
        rel_scores.append(judged["relevance"])
        details.append({"id": row["id"], "hit_rank": hit_rank, **judged})

    return {
        "mode": mode,
        "recall_at_k": round(statistics.mean(recalls) * 100, 1),
        "mrr": round(statistics.mean(mrrs), 3),
        "faithfulness": round(statistics.mean(faith_scores), 2),
        "relevance": round(statistics.mean(rel_scores), 2),
        "details": details,
    }


def main():
    dataset = json.loads(Path("eval_set.json").read_text(encoding="utf-8"))
    rag = LocalHybridRAG()

    modes = ["dense", "hybrid", "hybrid_rerank"]
    summaries = [evaluate_mode(rag, dataset, m) for m in modes]

    lines = [
        "# RAG Evaluation Report",
        "",
        "| Retrieval Mode | Recall@4 | MRR | Faithfulness (1–5) | Relevance (1–5) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['mode']}` | **{s['recall_at_k']}%** | {s['mrr']} | {s['faithfulness']} | {s['relevance']} |"
        )

    report = "\n".join(lines)
    Path("eval_report.md").write_text(report, encoding="utf-8")
    Path("eval_results.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()