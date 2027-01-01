"""Leave-one-out exclusion of source records from retrieval.

Dependency-free on purpose, so the evaluation runner can import it without
loading the Qdrant client.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterable, Iterator

_EXCLUDED: ContextVar[tuple[str, ...]] = ContextVar("excluded_source_ids", default=())


def excluded_source_ids() -> tuple[str, ...]:
    return _EXCLUDED.get()


@contextmanager
def exclude_source_ids(ids: Iterable[str]) -> Iterator[None]:
    """Within this block no retriever returns points built from these records."""
    token = _EXCLUDED.set(tuple(i for i in ids if i))
    try:
        yield
    finally:
        _EXCLUDED.reset(token)


def ids_to_exclude(row: dict, corpus: Iterable[dict]) -> list[str]:
    """The row's own id plus the ids of indexed records whose log_chunk is
    exactly the same. Merely similar logs are not excluded."""
    ids = {str(row.get("id", ""))}
    log = row.get("log_chunk")
    if log:
        ids.update(str(r.get("id", "")) for r in corpus if r.get("log_chunk") == log)
    return sorted(i for i in ids if i)
