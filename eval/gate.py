"""CI quality gate: exit 1 if the full-pipeline metrics regress below
eval/thresholds.json. Reads eval/results.json (run `make eval-ablations`
first) — in CI the ablation step runs before this gate."""

import json
import sys
from pathlib import Path


def main() -> int:
    thresholds = json.loads(Path("eval/thresholds.json").read_text())
    results_path = Path("eval/results.json")
    if not results_path.exists():
        print("GATE: no eval/results.json — run `make eval-ablations` first")
        return 1
    results = json.loads(results_path.read_text())
    full = next((c for c in results.get("configs", []) if c["config"] == "D_full_pipeline"), None)
    if full is None:
        print("GATE: D_full_pipeline config missing from results")
        return 1
    failures = []
    for metric, floor in thresholds.items():
        value = full.get(metric, 0)
        status = "PASS" if value >= floor else "FAIL"
        print(f"{status} {metric}: {value} (threshold {floor})")
        if value < floor:
            failures.append(metric)
    if failures:
        print(f"GATE FAILED: {failures}")
        return 1
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
