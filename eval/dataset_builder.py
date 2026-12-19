"""Golden-dataset schema validation. Every entry must carry question,
category, answerable flag and (for answerable items) the sections/docs
that constitute ground-truth relevance."""

import argparse
import json
from pathlib import Path

CATEGORIES = {"exact_lookup", "table_reasoning", "temporal_conflict", "multi_hop", "unanswerable"}
REQUIRED = ("id", "question", "category", "answerable", "relevant_sections", "relevant_doc_ids")


def validate_entry(entry: dict, line_no: int) -> list[str]:
    errors = []
    for field in REQUIRED:
        if field not in entry:
            errors.append(f"line {line_no}: missing field '{field}'")
    if entry.get("category") not in CATEGORIES:
        errors.append(f"line {line_no}: unknown category '{entry.get('category')}'")
    if entry.get("answerable") and not entry.get("relevant_sections"):
        errors.append(f"line {line_no}: answerable entry needs relevant_sections")
    if entry.get("category") == "unanswerable" and entry.get("answerable"):
        errors.append(f"line {line_no}: unanswerable category must have answerable=false")
    return errors


def load_dataset(path: Path) -> list[dict]:
    entries = []
    errors: list[str] = []
    seen: set[str] = set()
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        entry = json.loads(line)
        errors += validate_entry(entry, i)
        if entry.get("id") in seen:
            errors.append(f"line {i}: duplicate id '{entry.get('id')}'")
        seen.add(entry.get("id"))
        entries.append(entry)
    if errors:
        raise ValueError("Golden dataset invalid:\n" + "\n".join(errors))
    return entries


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--path", default="data/eval/golden_dataset.jsonl")
    args = p.parse_args()
    entries = load_dataset(Path(args.path))
    by_cat: dict[str, int] = {}
    for e in entries:
        by_cat[e["category"]] = by_cat.get(e["category"], 0) + 1
    print(f"OK: {len(entries)} entries validated. By category: {by_cat}")


if __name__ == "__main__":
    main()
