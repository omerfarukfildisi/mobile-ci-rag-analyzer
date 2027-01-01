"""Compare the legacy heuristic category with the hand-verified main_category.

Usage (from the repo root, with the project dependencies installed):
    python3 tools/compare_labels.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentops.evaluation_runner import Evaluator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default=str(ROOT / "agentops" / "data" / "dataset.jsonl"))
    args = parser.parse_args()

    rows = Evaluator(args.dataset).load_rows(0)
    if not rows:
        sys.exit(f"ERROR: no records in {args.dataset}")

    mismatches = []
    for row in rows:
        label = Evaluator.gt_main_category(row, "label")
        legacy = Evaluator.gt_main_category(row, "legacy")
        if legacy != label:
            error_type = str(row.get("metadata", {}).get("error_type", ""))
            mismatches.append((str(row["id"]), error_type, legacy, label))

    agree = len(rows) - len(mismatches)
    print(f"Agreement: {agree}/{len(rows)} ({agree / len(rows):.1%})")
    print(f"Mismatches: {len(mismatches)}")
    if not mismatches:
        return

    table = [("id", "error_type", "legacy", "main_category"), *mismatches]
    widths = [max(len(line[i]) for line in table) for i in range(4)]
    for line in table:
        print("  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip())


if __name__ == "__main__":
    main()
