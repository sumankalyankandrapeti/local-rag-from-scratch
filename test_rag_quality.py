import json
from pathlib import Path


def test_hybrid_rerank_meets_quality_gate():
    results = json.loads(Path("eval_results.json").read_text(encoding="utf-8"))
    best = next(r for r in results if r["mode"] == "hybrid_rerank")

    assert best["recall_at_k"] >= 85.0, f"Recall@4 dropped to {best['recall_at_k']}%"
    assert best["mrr"] >= 0.70, f"MRR dropped to {best['mrr']}"
    assert best["faithfulness"] >= 4.0, f"Faithfulness dropped to {best['faithfulness']}"
    assert best["relevance"] >= 4.0, f"Relevance dropped to {best['relevance']}"