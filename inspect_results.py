import json
from pathlib import Path

results = json.loads(Path("eval_results.json").read_text(encoding="utf-8"))
dataset = {row["id"]: row["question"] for row in json.loads(Path("eval_set.json").read_text(encoding="utf-8"))}

for mode_res in results:
    print(f"\n=== {mode_res['mode']} (Recall@4: {mode_res['recall_at_k']}%, MRR: {mode_res['mrr']}) ===")
    issues = [
        d for d in mode_res["details"]
        if d["hit_rank"] != 1 or d["faithfulness"] < 5 or d["relevance"] < 5
    ]
    if not issues:
        print("  All 15 queries hit rank #1 with 5/5 faithfulness & relevance!")
        continue
    for d in issues:
        print(f"  [{d['id']}] rank={d['hit_rank']} | faith={d['faithfulness']} | rel={d['relevance']}")
        print(f"      Q: {dataset.get(d['id'], '')}")
        print(f"      Judge: {d['reason']}")