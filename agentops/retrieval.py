"""What routing and RAG-All share when they turn search results into a prompt,
and how a failed search is reported.

Dependency-free on purpose, like loo.py, so the evaluation runner can import it
without loading the Qdrant client.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

HISTORICAL_LOG_TAIL_CHARS = 300


class RetrievalError(RuntimeError):
    """A search or an embedding failed during a strict (evaluation) retrieval."""


_STRICT: ContextVar[bool] = ContextVar("strict_retrieval", default=False)


@contextmanager
def strict_retrieval(strict: bool) -> Iterator[None]:
    """Within this block a failed embedding raises instead of being searched."""
    token = _STRICT.set(strict)
    try:
        yield
    finally:
        _STRICT.reset(token)


def check_vector(vector: list[float]) -> list[float]:
    """embed_text returns a zero vector when it fails; strict mode rejects it."""
    if _STRICT.get() and not any(vector):
        raise RetrievalError("embedding failed: zero query vector")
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
