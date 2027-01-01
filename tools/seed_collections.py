"""Rebuild the four RAG collections from agentops/data/dataset.jsonl.

The source path is fixed: evaluation sets such as fault_injection.jsonl must
never be indexed. The collections are dropped first, so nothing else survives.

Usage: python tools/seed_collections.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentops.rag.conflict_resolution import ConflictResolutionRAG
from agentops.rag.dependency import DependencyRAG
from agentops.rag.embedder import embed_text
from agentops.rag.historical_fix import HistoricalFixRAG
from agentops.rag.platform_knowledge import PlatformKnowledgeRAG

DATASET = ROOT / "agentops" / "data" / "dataset.jsonl"


def seed() -> dict[str, int]:
    historical = HistoricalFixRAG()
    dependency = DependencyRAG()
    platform = PlatformKnowledgeRAG()
    conflict = ConflictResolutionRAG()

    loaders = [
        (historical, lambda: historical.load_from_jsonl(str(DATASET))),
        # Also adds the hand-written default patterns. They come from no record,
        # have empty source_ids and are therefore never excluded.
        (dependency, lambda: dependency.seed_from_dataset(str(DATASET))),
        (platform, lambda: platform.seed_from_dataset(str(DATASET))),
        (conflict, lambda: conflict.seed_from_dataset(str(DATASET))),
    ]
    counts = {}
    for rag, load in loaders:
        name = rag.collection_name
        if name in [c.name for c in rag.client.get_collections().collections]:
            rag.client.delete_collection(name)
        rag.ensure_collection()
        load()
        counts[name] = rag.count()
    return counts


def main() -> None:
    # embed_text falls back to a zero vector on failure; refuse to index those.
    if not any(embed_text("probe")):
        sys.exit("Embedding failed: is Ollama running with nomic-embed-text?")
    for name, count in seed().items():
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
