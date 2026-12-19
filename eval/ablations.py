"""Four-way pipeline ablation: baseline -> structural -> hybrid -> full.
Writes eval/results.json and a Markdown comparison table to eval/results.md.
"""

import json
from pathlib import Path

from eval.rag_eval import CONFIGS, evaluate


def run_ablations(dataset) -> dict:
    rows = []
    for name, cfg in CONFIGS.items():
        out = evaluate(name, cfg, dataset)
        rows.append(out["metrics"])
        print(f"{name}: Recall@5={out['metrics']['recall_at_k']} "
              f"MRR={out['metrics']['mrr']} CitAcc={out['metrics']['citation_accuracy']} "
              f"AbstAcc={out['metrics']['abstention_accuracy']}")
    results = {"configs": rows}
    Path("eval/results.json").write_text(json.dumps(results, indent=2))
    md = _markdown_table(rows)
    Path("eval/results.md").write_text(md)
    print("\n" + md)
    return results


def _markdown_table(rows: list[dict]) -> str:
    cols = ["config", "recall_at_k", "mrr", "ndcg_at_5", "citation_accuracy",
            "abstention_accuracy", "faithfulness_proxy", "latency_p50_ms", "latency_p95_ms"]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from eval.dataset_builder import load_dataset

    dataset = load_dataset(Path("data/eval/golden_dataset.jsonl"))
    run_ablations(dataset)


if __name__ == "__main__":
    main()
