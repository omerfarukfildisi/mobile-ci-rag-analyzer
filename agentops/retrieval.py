"""What routing and RAG-All share when they turn search results into a prompt,
and how a failed search is reported.

Dependency-free on purpose, like loo.py, so the evaluation runner can import it
without loading the Qdrant client.
"""

from __future__ import annotations

from typing import Any

HISTORICAL_LOG_TAIL_CHARS = 300


class RetrievalError(RuntimeError):
    """A search or an embedding failed in the evaluation."""


class EmbeddingError(RuntimeError):
    """embed_text returned a zero vector, which is how it reports a failure."""


class QueryEmbeddingError(EmbeddingError):
    """The query could not be embedded, so no module can be searched."""


def check_query_vector(vector: list[float]) -> list[float]:
    if not any(vector):
        raise QueryEmbeddingError("embedding failed: zero query vector")
    return vector


def check_record_vector(vector: list[float], collection: str) -> list[float]:
    if not any(vector):
        raise EmbeddingError(
            f"embedding failed: zero vector for a {collection} record, nothing was written "
            "(is Ollama running with nomic-embed-text?)")
    return vector


def format_historical(result: Any) -> str:
    """One past failure as a prompt example."""
    lines = [
        f"[historical] Category: {result.category}",
        f"Log: {result.failure_log[-HISTORICAL_LOG_TAIL_CHARS:]}",
        f"Notes: {result.fix_description}",
    ]
    if result.fix:
        lines.append(f"Fix: {result.fix}")
    return "\n".join(lines)


def rag_source(module: str, result) -> dict:
    """What the result files record about one retrieved example."""
    return {"module": module, "source_ids": list(result.source_ids), "score": round(result.score, 4)}


def fit_context(examples: list[tuple[str, dict]], max_chars: int) -> tuple[str, list[dict], int]:
    """Joins (text, source) examples. Over the limit, whole examples are dropped
    from the end. Returns (context, sources of the kept ones, number dropped)."""
    kept = len(examples)
    while True:
        context = "\n".join(text for text, _ in examples[:kept]).strip()
        if len(context) <= max_chars or kept == 0:
            break
        kept -= 1
    return context, [source for _, source in examples[:kept]], len(examples) - kept
