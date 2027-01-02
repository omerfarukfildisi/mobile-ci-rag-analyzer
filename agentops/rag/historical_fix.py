# src/agentops/rag/historical_fix.py
"""
Historical Fix RAG Module

Geçmiş failure → fix pairs'i Qdrant'a index'ler ve sorgular.
Her failure kategorisi bu modülü kullanır.

Knowledge base kaynakları:
- Şirket Jenkins logları + fix commit'leri
- GitHub Actions public mobile failure logs
- Manuel olarak eklenen failure-fix pair'leri
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Optional

from .qdrant_client import (
    get_qdrant_client,
    apply_exclusions,
    PointStruct,
    VectorParams,
    Filter,
    FieldCondition,
    MatchValue,
    Distance,
)
from .embedder import embed_text
from ..retrieval import check_query_vector, check_record_vector


COLLECTION_NAME = "historical_fixes"
VECTOR_SIZE = 768  # nomic-embed-text


@dataclass
class FixRecord:
    """
    Bir failure → fix pair'ini temsil eder.
    """
    failure_log: str          # Ham log veya log özeti
    fix_description: str      # Fix'in açıklaması
    fix_diff: str             # Unified diff (varsa)
    category: str             # Ana kategori (build_artifact, dependency, vs.)
    platform: str             # ios | android | shared
    source: str               # jenkins | github_actions | manual
    tags: list[str] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)  # dataset record ids
    fix: str = ""             # What was done to fix it; empty when unknown

    def to_payload(self) -> dict:
        return {
            "failure_log": self.failure_log,
            "fix_description": self.fix_description,
            "fix_diff": self.fix_diff,
            "category": self.category,
            "platform": self.platform,
            "source": self.source,
            "tags": self.tags,
            "source_ids": self.source_ids,
            "fix": self.fix,
        }

    def get_embed_text(self) -> str:
        """
        Index'lenecek metin: failure log + fix description birleşimi.
        Semantik arama bu metin üzerinden yapılır.
        """
        return f"FAILURE:\n{self.failure_log}\n\nFIX:\n{self.fix_description}"

    def get_id(self) -> str:
        """
        Deterministic UUID — aynı log+fix pair tekrar index'lenmez.
        """
        raw = self.failure_log + self.fix_description
        return str(uuid.UUID(hashlib.md5(raw.encode()).hexdigest()))


@dataclass
class FixResult:
    """
    RAG sorgusunun döndürdüğü bir sonuç.
    """
    fix_description: str
    fix_diff: str
    category: str
    platform: str
    source: str
    score: float
    tags: list[str] = field(default_factory=list)
    failure_log: str = ""
    fix: str = ""
    source_ids: list[str] = field(default_factory=list)


class HistoricalFixRAG:
    """
    Historical Fix RAG modülü.

    Kullanım:
        rag = HistoricalFixRAG()
        rag.ensure_collection()

        # Index'le
        rag.index(FixRecord(...))

        # Sorgula
        results = rag.retrieve("pod install failed", category="dependency", top_k=3)
    """

    def __init__(
        self,
        qdrant_url: str = "",  # Artık kullanılmıyor, geriye dönük uyumluluk için tutuldu
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.client = get_qdrant_client()
        self.collection_name = collection_name

    # ------------------------------------------------------------------
    # Collection yönetimi
    # ------------------------------------------------------------------

    def ensure_collection(self) -> None:
        """Collection yoksa oluşturur, varsa dokunmaz."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=VECTOR_SIZE,
                    distance=Distance.COSINE,
                ),
            )
            print(f"✅ Collection '{self.collection_name}' oluşturuldu.")
        else:
            print(f"ℹ️  Collection '{self.collection_name}' zaten mevcut.")

    # ------------------------------------------------------------------
    # Index
    # ------------------------------------------------------------------

    def index(self, record: FixRecord) -> str:
        """
        Tek bir FixRecord'u Qdrant'a ekler.
        Aynı ID zaten varsa üzerine yazar (upsert).
        Returns: point ID
        """
        text = record.get_embed_text()
        vector = check_record_vector(embed_text(text), self.collection_name)
        point_id = record.get_id()

        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=record.to_payload(),
                )
            ],
        )
        return point_id

    def index_batch(self, records: list[FixRecord]) -> list[str]:
        """
        Birden fazla FixRecord'u batch olarak index'ler.
        """
        points = []
        ids = []

        for record in records:
            text = record.get_embed_text()
            vector = check_record_vector(embed_text(text), self.collection_name)
            point_id = record.get_id()

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=record.to_payload(),
                )
            )
            ids.append(point_id)

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        print(f"✅ {len(points)} kayıt index'lendi.")
        return ids

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        category: Optional[str] = None,
        platform: Optional[str] = None,
        top_k: int = 5,
    ) -> list[FixResult]:
        """
        Verilen query'ye en yakın fix'leri döndürür.

        Args:
            query: Failure log veya hata mesajı
            category: Filtre — sadece bu kategoriden getir (opsiyonel)
            platform: Filtre — ios | android | shared (opsiyonel)
            top_k: Kaç sonuç döndürülsün
        """
        vector = check_query_vector(embed_text(query))

        # Filtre oluştur
        conditions = []
        if category:
            conditions.append(
                FieldCondition(key="category", match=MatchValue(value=category))
            )
        if platform:
            conditions.append(
                FieldCondition(key="platform", match=MatchValue(value=platform))
            )

        query_filter = Filter(must=conditions) if conditions else None

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=vector,
            query_filter=apply_exclusions(query_filter),
            limit=top_k,
            with_payload=True,
        )

        return [
            FixResult(
                fix_description=r.payload.get("fix_description", ""),
                fix_diff=r.payload.get("fix_diff", ""),
                category=r.payload.get("category", ""),
                platform=r.payload.get("platform", ""),
                source=r.payload.get("source", ""),
                score=r.score,
                tags=r.payload.get("tags", []),
                failure_log=r.payload.get("failure_log", ""),
                fix=r.payload.get("fix", ""),
                source_ids=r.payload.get("source_ids", []),
            )
            for r in results
        ]

    # ------------------------------------------------------------------
    # Yardımcı
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Collection'daki toplam kayıt sayısı."""
        return self.client.count(collection_name=self.collection_name).count

    def load_from_json(self, path: str) -> int:
        """
        JSON dosyasından toplu index.
        Beklenen format:
        [
          {
            "failure_log": "...",
            "fix_description": "...",
            "fix_diff": "...",
            "category": "dependency",
            "platform": "ios",
            "source": "jenkins",
            "tags": ["cocoapods", "version"]
          },
          ...
        ]
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        records = [FixRecord(**item) for item in data]
        self.index_batch(records)
        return len(records)

    def load_from_jsonl(self, path: str) -> int:
        """
        JSONL dosyasından toplu index.
        Her satır dataset.jsonl formatında bir kayıt içerir.

        dataset.jsonl → FixRecord dönüşümü:
          log_chunk          → failure_log
          expected_response  → fix_description
          fix.code           → fix_diff
          fix.description    → fix (yoksa fix.code; fix metinse kendisi)
          metadata.platform  → platform
          main_category      → category (elle doğrulanmış etiket)
          "jenkins"          → source (sabit)
          id                 → tags[0]
        """
        from ..log_models import MAIN_CATEGORIES

        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)

                category = item.get("main_category")
                if category not in MAIN_CATEGORIES:
                    raise ValueError(
                        f"record {item.get('id', '<no id>')!r} has no valid main_category")

                fix_code = ""
                fix = item.get("fix", {})
                if isinstance(fix, dict):
                    fix_code = fix.get("code", fix.get("diff", ""))
                    fix_text = fix.get("description") or fix.get("code") or ""
                else:
                    fix_text = fix if isinstance(fix, str) else ""

                # fix_description: önce expected_response, yoksa ground_truth_rca
                fix_description = (
                    item.get("expected_response")
                    or item.get("ground_truth_rca")
                    or ""
                )

                record = FixRecord(
                    failure_log=item.get("log_chunk", ""),
                    fix_description=fix_description,
                    fix_diff=fix_code,
                    category=category,
                    platform=item.get("metadata", {}).get("platform", "ios"),
                    source="jenkins",
                    tags=[item.get("id", "")],
                    source_ids=[item["id"]],
                    fix=fix_text,
                )
                records.append(record)

        self.index_batch(records)
        return len(records)