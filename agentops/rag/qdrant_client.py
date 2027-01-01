# src/agentops/rag/qdrant_client.py
"""
Qdrant Vector Client — Wrapper

Gerçek qdrant-client kütüphanesini kullanır.
Bağlantı ortam değişkenlerinden okunur:
  QDRANT_URL      → Qdrant sunucu adresi   (varsayılan: http://localhost:6333)
  QDRANT_API_KEY  → Cloud/auth token       (opsiyonel)

Yerel geliştirme için Docker ile hızlıca başlatabilirsiniz:
  docker run -p 6333:6333 qdrant/qdrant
"""

from __future__ import annotations

import os
from typing import Optional

from ..loo import excluded_source_ids

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    CountResult,
)

__all__ = [
    "QdrantClient",
    "get_qdrant_client",
    "VectorParams",
    "PointStruct",
    "Filter",
    "FieldCondition",
    "MatchValue",
    "Distance",
    "CountResult",
    "apply_exclusions",
]


def get_qdrant_client() -> QdrantClient:
    """
    Ortam değişkenlerinden Qdrant bağlantısı oluşturur.

    Öncelik sırası:
      1. QDRANT_URL env var
      2. Varsayılan: http://localhost:6333

    API key varsa (Qdrant Cloud vb.) QDRANT_API_KEY env var ile verilir.
    """
    url     = os.getenv("QDRANT_URL",    "http://localhost:6333")
    api_key = os.getenv("QDRANT_API_KEY", None)

    if api_key:
        return QdrantClient(url=url, api_key=api_key)
    return QdrantClient(url=url)


def apply_exclusions(query_filter: Optional[Filter]) -> Optional[Filter]:
    """Adds must_not conditions for the source records excluded via agentops.loo."""
    excluded = excluded_source_ids()
    if not excluded:
        return query_filter
    must_not = [
        FieldCondition(key="source_ids", match=MatchValue(value=source_id))
        for source_id in excluded
    ]
    if query_filter is None:
        return Filter(must_not=must_not)
    return Filter(
        must=query_filter.must,
        should=query_filter.should,
        must_not=list(query_filter.must_not or []) + must_not,
    )
