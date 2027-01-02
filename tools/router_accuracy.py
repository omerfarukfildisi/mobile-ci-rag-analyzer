"""Accuracy of the keyword and kNN routers against the main_category labels.
No LLM is called; needs the seeded Qdrant collections and Ollama embeddings.

Leave-one-out is on: a record and records with an identical log never vote.

Usage: python tools/router_accuracy.py [--out eval_results/v3/router_accuracy.md]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentops.analyzer import KNN_ROUTER_K, OllamaAnalyzer, keyword_category, knn_category
from agentops.evaluation_runner import INDEXED_DATASET, Evaluator
from agentops.loo import exclude_source_ids, ids_to_exclude
from agentops.rag.embedder import embed_text
from agentops.rag.historical_fix import HistoricalFixRAG

DATASETS = {
    "jenkins": INDEXED_DATASET,
    "fault injection": ROOT / "agentops" / "data" / "fault_injection.jsonl",
}
CATEGORIES = ["build_artifact", "dependency", "merge_conflict", "signing", "authentication", "resource"]


def predict(rows: list[dict], corpus: list[dict], historical) -> dict[str, list[tuple[str, str]]]:
    """{router: [(true category, guessed category)]}"""
    analyzer = OllamaAnalyzer()
    pairs: dict[str, list[tuple[str, str]]] = {"keyword": [], "knn": []}
    for row in rows:
        log = Evaluator.to_cilog(row, 0)
        truth = Evaluator.gt_main_category_label(row)
        # The same query text the analyzer builds.
        query = analyzer._extract_failure_chunk(log.raw_log)[-1200:]
        with exclude_source_ids(ids_to_exclude(row, corpus)):
            guess = knn_category(historical, query)
        if not guess:
            raise RuntimeError(f"no neighbors for {row['id']}: is historical_fixes seeded?")
        pairs["keyword"].append((truth, keyword_category(log.raw_log)))
        pairs["knn"].append((truth, guess))
    return pairs


def confusion_table(pairs: list[tuple[str, str]]) -> list[str]:
    counts = Counter(pairs)
    lines = [
        "| true \\ guessed | " + " | ".join(CATEGORIES) + " | total | recall |",
        "|---" * (len(CATEGORIES) + 3) + "|",
    ]
    for truth in CATEGORIES:
        cells = [counts[(truth, guess)] for guess in CATEGORIES]
        total = sum(cells)
        recall = f"{counts[(truth, truth)] / total:.2f}" if total else "-"
        lines.append(f"| {truth} | " + " | ".join(map(str, cells)) + f" | {total} | {recall} |")
    guessed = [sum(counts[(t, g)] for t in CATEGORIES) for g in CATEGORIES]
    lines.append("| total | " + " | ".join(map(str, guessed)) + f" | {len(pairs)} | |")
    return lines


def report(results: dict[str, dict[str, list[tuple[str, str]]]]) -> str:
    lines = [
        "# Router accuracy",
        "",
        "Category guessed by each router against the `main_category` label; no LLM involved.",
        f"kNN: majority of the {KNN_ROUTER_K} most similar `historical_fixes` records, no category or "
        "platform filter, ties to the most similar neighbor. Leave-one-out is on.",
        "",
        "| dataset | router | correct | accuracy |",
        "|---|---|---|---|",
    ]
    for dataset, routers in results.items():
        for router, pairs in routers.items():
            correct = sum(t == g for t, g in pairs)
            lines.append(f"| {dataset} | {router} | {correct}/{len(pairs)} | {correct / len(pairs):.4f} |")
    for dataset, routers in results.items():
        for router, pairs in routers.items():
            lines += ["", f"## {dataset}: {router}", ""] + confusion_table(pairs)
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(ROOT / "eval_results" / "v3" / "router_accuracy.md"))
    args = p.parse_args()
    # embed_text falls back to a zero vector on failure; refuse to vote on those.
    if not any(embed_text("probe")):
        sys.exit("Embedding failed: is Ollama running with nomic-embed-text?")
    corpus = Evaluator(str(INDEXED_DATASET)).load_rows(0)
    historical = HistoricalFixRAG()
    results = {
        name: predict(Evaluator(str(path)).load_rows(0), corpus, historical)
        for name, path in DATASETS.items()
    }
    text = report(results)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
