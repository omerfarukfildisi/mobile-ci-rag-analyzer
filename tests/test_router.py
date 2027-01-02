"""RAG-Routing category router, empty-context fallback and category definitions.
Uses an in-memory Qdrant, hand-made vectors and a fake LLM."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from qdrant_client import QdrantClient
except ImportError:  # pragma: no cover
    QdrantClient = None

QUERY_LOG = "error: something went wrong"


def _vector(similarity: float) -> list[float]:
    """A vector with the given cosine similarity to the query vector."""
    return [similarity, (1 - similarity ** 2) ** 0.5] + [0.0] * 766


@unittest.skipIf(QdrantClient is None, "qdrant-client is not installed")
class RouterTest(unittest.TestCase):
    def setUp(self) -> None:
        from agentops.rag import conflict_resolution, dependency, historical_fix, platform_knowledge

        self.historical_fix = historical_fix
        client = QdrantClient(":memory:")
        self.vectors: dict[str, list[float]] = {}
        embed = lambda text: next(
            (v for marker, v in self.vectors.items() if marker in text), _vector(1.0))
        for module in (historical_fix, dependency, platform_knowledge, conflict_resolution):
            for attr, value in (("get_qdrant_client", lambda: client), ("embed_text", embed)):
                patcher = mock.patch.object(module, attr, value)
                patcher.start()
                self.addCleanup(patcher.stop)
        for rag in (historical_fix.HistoricalFixRAG(), dependency.DependencyRAG(),
                    platform_knowledge.PlatformKnowledgeRAG(),
                    conflict_resolution.ConflictResolutionRAG()):
            rag.ensure_collection()
        env = mock.patch.dict("os.environ")
        env.start()
        self.addCleanup(env.stop)

    def _index(self, record_id: str, category: str, similarity: float,
               platform: str = "ios", log: str = "") -> None:
        marker = f"<{record_id}>"
        self.vectors[marker] = _vector(similarity)
        self.historical_fix.HistoricalFixRAG().index_batch([self.historical_fix.FixRecord(
            failure_log=log or marker, fix_description=f"fix {marker}", fix_diff="",
            category=category, platform=platform, source="jenkins",
            tags=[record_id], source_ids=[record_id])])

    def _run(self, rows: list[dict], corpus: list[dict] | None = None, **cfg) -> tuple[dict, list[str]]:
        from agentops import evaluation_runner as runner
        from agentops.analyzer import OllamaAnalyzer

        prompts: list[str] = []

        def fake_llm(analyzer, model, prompt):
            prompts.append(prompt)
            return json.dumps({"main_category": "resource", "category": "x", "confidence": 1})

        with tempfile.TemporaryDirectory() as tmp:
            indexed = Path(tmp) / "corpus.jsonl"
            indexed.write_text("".join(json.dumps(r) + "\n" for r in corpus or rows))
            # RAGAllAnalyzer has its own _call_ollama.
            with mock.patch.object(runner, "INDEXED_DATASET", indexed), \
                    mock.patch.object(OllamaAnalyzer, "_call_ollama", fake_llm), \
                    mock.patch.object(runner.RAGAllAnalyzer, "_call_ollama", fake_llm):
                cfg = {"name": "t", "model": "m", "rag_enabled": True, **cfg}
                result = runner.Evaluator("unused").run(runner.EvalConfig(**cfg), rows)
        self.assertEqual(result["hard_errors"], 0, result["per_row"])
        return result, prompts

    @staticmethod
    def _row(record_id: str = "self", category: str = "signing", log: str = QUERY_LOG) -> dict:
        return {"id": record_id, "main_category": category, "log_chunk": log,
                "metadata": {"platform": "ios"}}

    def test_majority_wins_and_a_tie_goes_to_the_most_similar_neighbor(self) -> None:
        from agentops.analyzer import vote_category

        def n(category: str, score: float) -> SimpleNamespace:
            return SimpleNamespace(category=category, score=score)

        self.assertEqual(vote_category(
            [n("signing", 0.9), n("resource", 0.5), n("resource", 0.4)]), "resource")
        # Tie between signing and resource; the most similar neighbor of all
        # belongs to neither and does not decide.
        self.assertEqual(vote_category(
            [n("resource", 0.6), n("signing", 0.8), n("resource", 0.7), n("signing", 0.5),
             n("dependency", 0.9)]), "signing")

    def test_knn_vote_leaves_out_the_record_and_its_twin(self) -> None:
        # With themselves: dependency 3, signing 2. Without: signing 2, dependency 1.
        self._index("self", "dependency", 0.99, log=QUERY_LOG + " a")
        self._index("twin", "dependency", 0.98, log=QUERY_LOG + " b")
        self._index("n1", "dependency", 0.70)
        self._index("n2", "signing", 0.60)
        self._index("n3", "signing", 0.50)
        rows = [self._row("self"), self._row("twin")]

        result, _ = self._run(rows[:1], corpus=rows)
        [row] = result["per_row"]
        self.assertEqual(row["excluded_ids"], ["self", "twin"])
        self.assertEqual((row["router"], row["guessed_category"]), ("knn", "signing"))

        result, _ = self._run(rows[:1], corpus=rows, loo=False)
        self.assertEqual(result["per_row"][0]["guessed_category"], "dependency")

    def test_knn_ignores_platform_and_uses_five_neighbors(self) -> None:
        for i in range(3):
            self._index(f"near{i}", "signing", 0.9, platform="android")
        for i in range(2):
            self._index(f"mid{i}", "resource", 0.8)
        for i in range(4):
            self._index(f"far{i}", "resource", 0.1)
        result, _ = self._run([self._row()])
        self.assertEqual(result["per_row"][0]["guessed_category"], "signing")

    def test_oracle_routes_on_the_true_category(self) -> None:
        self._index("other", "resource", 0.9)
        self._index("true", "signing", 0.2)
        result, prompts = self._run([self._row(category="signing")], router="oracle")
        [row] = result["per_row"]
        self.assertEqual((row["router"], row["guessed_category"]), ("oracle", "signing"))
        self.assertIn("[historical] fix <true>", prompts[0])
        self.assertNotIn("fix <other>", prompts[0])

    def test_keyword_router_keeps_the_pattern_guess(self) -> None:
        from agentops.analyzer import keyword_category

        self._index("n1", "signing", 0.9)
        result, _ = self._run([self._row()], router="keyword")
        self.assertEqual(result["per_row"][0]["guessed_category"], keyword_category(QUERY_LOG))

    def test_empty_platform_search_falls_back_to_category_only(self) -> None:
        self._index("droid", "signing", 0.9, platform="android")
        result, prompts = self._run([self._row()])
        self.assertTrue(result["per_row"][0]["rag_fallback"])
        self.assertIn("[historical] fix <droid>", prompts[0])

        self._index("ios", "signing", 0.5, platform="ios")
        result, prompts = self._run([self._row()])
        self.assertFalse(result["per_row"][0]["rag_fallback"])
        self.assertIn("fix <ios>", prompts[0])
        self.assertNotIn("fix <droid>", prompts[0])

    def test_other_modes_do_not_route(self) -> None:
        self._index("n1", "signing", 0.9, platform="android")
        for cfg in ({"rag_enabled": False}, {"rag_all": True}):
            result, _ = self._run([self._row()], **cfg)
            [row] = result["per_row"]
            self.assertEqual(
                (row["router"], row["guessed_category"], row["rag_fallback"]), (None, None, False))

    def test_definitions_are_in_the_task_section_of_all_three_modes(self) -> None:
        guideline = (ROOT / "docs" / "labeling_guideline.md").read_text(encoding="utf-8")
        table = "\n".join(line for line in guideline.splitlines() if line.startswith("|"))
        self.assertEqual(sum(line.startswith("| R") for line in table.splitlines()), 7)  # header + R1-R6
        self._index("n1", "signing", 0.9)
        for cfg in ({"rag_enabled": False}, {"rag_all": True}, {}):
            _, [prompt] = self._run([self._row()], **cfg)
            task = prompt.split("=== TASK ===")[1]
            self.assertIn(table, task, cfg)

    def test_router_is_a_cli_option_defaulting_to_knn(self) -> None:
        from agentops import evaluation_runner as runner

        with mock.patch.object(sys, "argv", ["evaluation_runner"]):
            self.assertEqual(runner.parse_args().router, "knn")
        self.assertEqual(runner.EvalConfig(name="t", model="m", rag_enabled=True).router, "knn")


if __name__ == "__main__":
    unittest.main()
