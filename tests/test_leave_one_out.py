"""Leave-one-out retrieval. Uses an in-memory Qdrant and a fake embedder,
so neither a Qdrant server nor Ollama is needed."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

try:
    from qdrant_client import QdrantClient
except ImportError:  # pragma: no cover
    QdrantClient = None


def _fake_embed(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest()
    return [(digest[i % 32] - 127.5) / 127.5 for i in range(768)]


def _rows(name: str) -> list[dict]:
    path = ROOT / "agentops" / "data" / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@unittest.skipIf(QdrantClient is None, "qdrant-client is not installed")
class LeaveOneOutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import seed_collections
        from agentops.rag import conflict_resolution, dependency, historical_fix, platform_knowledge

        client = QdrantClient(":memory:")
        for module in (historical_fix, dependency, platform_knowledge, conflict_resolution):
            for attr, value in (("get_qdrant_client", lambda: client), ("embed_text", _fake_embed)):
                patcher = mock.patch.object(module, attr, value)
                patcher.start()
                cls.addClassCleanup(patcher.stop)
        cls.client = client
        cls.counts = seed_collections.seed()
        cls.retrievers = {
            "historical_fixes": historical_fix.HistoricalFixRAG(),
            "dependency_knowledge": dependency.DependencyRAG(),
            "platform_knowledge": platform_knowledge.PlatformKnowledgeRAG(),
            "conflict_resolution": conflict_resolution.ConflictResolutionRAG(),
        }

    def _points(self, collection: str) -> list:
        return self.client.scroll(collection, limit=10_000, with_payload=True)[0]

    def _search(self, collection: str, query: str) -> list:
        kwargs = {"query": query, "top_k": 10_000}
        if collection == "dependency_knowledge":
            kwargs["min_score"] = -1.0
        return self.retrievers[collection].retrieve(**kwargs)

    def test_points_carry_their_source_id(self) -> None:
        dataset_ids = {r["id"] for r in _rows("dataset.jsonl")}
        from agentops.rag.dependency import DEFAULT_DEPENDENCY_SEED

        for collection in self.retrievers:
            points = self._points(collection)
            self.assertTrue(points, collection)
            without_source = 0
            for point in points:
                ids = point.payload["source_ids"]
                without_source += not ids
                self.assertLessEqual(set(ids), dataset_ids, collection)
            # Only the hand-written dependency patterns have no source record.
            expected = len(DEFAULT_DEPENDENCY_SEED) if collection == "dependency_knowledge" else 0
            self.assertEqual(without_source, expected, collection)

    def test_historical_category_is_the_frozen_label(self) -> None:
        labels = {r["id"]: r["main_category"] for r in _rows("dataset.jsonl")}
        for point in self._points("historical_fixes"):
            [record_id] = point.payload["source_ids"]
            self.assertEqual(point.payload["category"], labels[record_id], record_id)

    def test_records_with_an_identical_log_are_excluded_too(self) -> None:
        from agentops import evaluation_runner as runner
        from agentops.loo import excluded_source_ids, ids_to_exclude

        corpus = _rows("dataset.jsonl")
        by_log: dict[str, list[dict]] = {}
        for row in corpus:
            by_log.setdefault(row["log_chunk"], []).append(row)
        twins = next(group for group in by_log.values() if len(group) > 1)
        twin_ids = sorted(r["id"] for r in twins)

        returned: list[str] = []
        excluded: list[tuple[str, ...]] = []

        def fake_analyze(analyzer, log):
            excluded.append(excluded_source_ids())
            for collection in self.retrievers:
                for result in self._search(collection, log.raw_log):
                    returned.extend(result.tags)
            return mock.Mock(main_category="resource", explanation="", confidence=0.0)

        with mock.patch.object(runner.EvalAnalyzer, "analyze", fake_analyze), \
                mock.patch.dict(runner.os.environ):
            cfg = runner.EvalConfig(name="t", model="m", rag_enabled=True)
            runner.Evaluator("unused").run(cfg, [twins[0]])
        self.assertEqual(excluded, [tuple(twin_ids)])
        self.assertTrue(returned)
        self.assertFalse(set(twin_ids) & set(returned))

        similar = dict(twins[0], id="similar", log_chunk=twins[0]["log_chunk"] + " ")
        self.assertEqual(ids_to_exclude(similar, corpus), ["similar"])

    def test_fault_injection_is_never_indexed(self) -> None:
        fault_ids = {r["id"] for r in _rows("fault_injection.jsonl")}
        for collection in self.retrievers:
            for point in self._points(collection):
                self.assertFalse(fault_ids & set(point.payload["source_ids"]), collection)
                self.assertFalse(fault_ids & set(point.payload.get("tags", [])), collection)

    def test_searches_never_return_the_excluded_record(self) -> None:
        from agentops.loo import exclude_source_ids

        for collection in self.retrievers:
            points = self._points(collection)
            for record_id in sorted({i for p in points for i in p.payload["source_ids"]}):
                own = [p for p in points if record_id in p.payload["source_ids"]]
                with exclude_source_ids([record_id]):
                    results = self._search(collection, record_id)
                self.assertFalse(
                    [r for r in results if record_id in r.tags], (collection, record_id))
                # Exactly the record's own points are missing: the filter is
                # neither a no-op nor dropping everything.
                self.assertEqual(len(results), len(points) - len(own), (collection, record_id))
            self.assertEqual(len(self._search(collection, "no exclusion")), len(points))

    def test_runner_excludes_the_analyzed_record_unless_disabled(self) -> None:
        from agentops import evaluation_runner as runner
        from agentops.loo import excluded_source_ids

        seen: list[tuple[str, ...]] = []

        def fake_analyze(self, log):
            seen.append(excluded_source_ids())
            return mock.Mock(main_category="resource", explanation="", confidence=0.0)

        row = {"id": "example-1", "main_category": "resource", "log_chunk": "x"}
        with mock.patch.object(runner.EvalAnalyzer, "analyze", fake_analyze), \
                mock.patch.dict(runner.os.environ):
            for loo in (True, False):
                cfg = runner.EvalConfig(name="t", model="m", rag_enabled=True, loo=loo)
                runner.Evaluator("unused").run(cfg, [row])
        self.assertEqual(seen, [("example-1",), ()])

        with mock.patch.object(sys, "argv", ["evaluation_runner"]):
            self.assertFalse(runner.parse_args().no_loo)
        self.assertTrue(runner.EvalConfig(name="t", model="m", rag_enabled=True).loo)


if __name__ == "__main__":
    unittest.main()
