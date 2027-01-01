"""Add the hand-verified main_category labels to the dataset.

Usage (from the repo root):
    python3 tools/apply_labels.py

Safe to re-run: an existing main_category is overwritten with the CSV value.
Nothing is written unless every check passes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "agentops" / "data"

ALLOWED = (
    "build_artifact",
    "dependency",
    "merge_conflict",
    "signing",
    "authentication",
    "resource",
)

# The dataset mixes two separator styles, so each line keeps its own.
SEPARATORS = ((", ", ": "), (",", ":"))


class LabelError(Exception):
    pass


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "main_category"]:
            raise LabelError(f"{path}: expected header 'id,main_category', got {reader.fieldnames}")
        for row in reader:
            rid, category = row["id"], row["main_category"]
            if rid in labels:
                raise LabelError(f"duplicate id in CSV: {rid}")
            if category not in ALLOWED:
                raise LabelError(f"invalid category for {rid}: {category!r}")
            labels[rid] = category
    return labels


def dump(record: dict, separators: tuple[str, str]) -> str:
    return json.dumps(record, ensure_ascii=False, separators=separators)


def apply_labels(text: str, labels: dict[str, str]) -> tuple[str, list[dict]]:
    """Return the labeled JSONL text and its records."""
    out: list[str] = []
    records: list[dict] = []
    seen: set[str] = set()

    # split("\n") keeps the presence or absence of a trailing newline intact.
    for number, line in enumerate(text.split("\n"), start=1):
        if not line:
            out.append(line)
            continue
        record = json.loads(line)
        rid = record["id"]
        if rid in seen:
            raise LabelError(f"duplicate id in dataset: {rid}")
        seen.add(rid)

        separators = next((s for s in SEPARATORS if dump(record, s) == line), None)
        if separators is None:
            raise LabelError(f"line {number} ({rid}): formatting cannot be reproduced exactly")

        if rid in labels:
            record["main_category"] = labels[rid]
            records.append(record)
            out.append(dump(record, separators))

    missing_labels = sorted(seen - labels.keys())
    if missing_labels:
        raise LabelError(f"ids in dataset but not in CSV: {missing_labels}")
    unknown_ids = sorted(labels.keys() - seen)
    if unknown_ids:
        raise LabelError(f"ids in CSV but not in dataset: {unknown_ids}")

    return "\n".join(out), records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.jsonl")
    parser.add_argument("--labels", type=Path, default=DATA_DIR / "main_category_labels.csv")
    args = parser.parse_args()

    try:
        labels = load_labels(args.labels)
        # Bytes in, bytes out: no newline translation.
        text, records = apply_labels(args.dataset.read_bytes().decode("utf-8"), labels)
    except LabelError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    args.dataset.write_bytes(text.encode("utf-8"))

    print(f"Labeled records: {len(records)}")
    counts = Counter(r["main_category"] for r in records)
    for category in sorted(ALLOWED, key=lambda c: -counts[c]):
        print(f"  {category:<16}{counts[category]:>4}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
