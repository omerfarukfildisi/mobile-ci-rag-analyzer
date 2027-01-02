"""What goes into the prompt and into the result rows: past-failure examples,
context limits, the similar-failures hint and retrieval errors.
Uses an in-memory Qdrant, hand-made vectors and a fake LLM."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
import uuid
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
HINT_TITLE = "=== SIMILAR PAST FAILURES ==="


def _vector(similarity: float) -> list[float]:
    """A vector with the given cosine similarity to the query vector."""
    return [similarity, (1 - similarity ** 2) ** 0.5] + [0.0] * 766


def _row(record_id: str = "self", category: str = "signing", log: str = QUERY_LOG) -> dict:
    return {"id": record_id, "main_category": category, "log_chunk": log,
            "metadata": {"platform": "ios"}}


def _section(prompt: str, title: str) -> str:
    """The body of one === section === of the prompt, "" when absent."""
    if title not in prompt:
        return ""
    return prompt.split(title + "\n")[1].split("\n\n===")[0]


@unittest.skipIf(QdrantClient is None, "qdrant-client is not installed")
class RagContextTest(unittest.TestCase):
    def setUp(self) -> None:
        from agentops.rag import conflict_resolution, dependency, historical_fix, platform_knowledge

        self.historical_fix = historical_fix
        self.dependency = dependency
        self.platform = platform_knowledge
        self.conflict = conflict_resolution
        self.client = client = QdrantClient(":memory:")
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
        env = mock.patch.dict("os.environ", {"ENABLE_PENDING_STORE": "0"})
        env.start()
        self.addCleanup(env.stop)

    def _record(self, record_id: str, category: str = "signing", log: str = "", fix: str = ""):
        marker = f"<{record_id}>"
        return self.historical_fix.FixRecord(
            failure_log=log or marker, fix_description=f"notes {marker}", fix_diff="",
            category=category, platform="ios", source="jenkins",
            tags=[record_id], source_ids=[record_id], fix=fix)

    def _index(self, record_id: str, category: str = "signing", similarity: float = 0.5,
               log: str = "", fix: str = "") -> None:
        self.vectors[f"<{record_id}>"] = _vector(similarity)
        self.historical_fix.HistoricalFixRAG().index_batch(
            [self._record(record_id, category, log, fix)])

    def _index_other_modules(self, n: int) -> None:
        self.platform.PlatformKnowledgeRAG().index_batch([self.platform.PlatformRecord(
            title=f"p{i}", error_pattern="e", explanation="x", fix=f"platform fix {i}",
            platform="ios", tool="xcode", tool_version="", source="jenkins",
            source_ids=[f"plat{i}"]) for i in range(n)])
        self.conflict.ConflictResolutionRAG().index_batch([self.conflict.ConflictRecord(
            conflict_snippet=f"c{i}", resolution=f"conflict fix {i}", resolved_snippet="",
            conflict_type="semantic", file_type="other", platform="ios", explanation="x",
            source_ids=[f"conf{i}"]) for i in range(n)])
        self.dependency.DependencyRAG().index_batch([self.dependency.DependencyRecord(
            package_name=f"d{i}", error_pattern="e", resolution=f"dependency fix {i}",
            manifest_type="spm", platform="ios", example_fix="")  # hand-written: no source_ids
            for i in range(n)])

    def _evaluate(self, rows: list[dict], corpus: list[dict] | None = None,
                  reply: dict | str | None = None, **cfg) -> tuple[dict, list[str]]:
        from agentops import evaluation_runner as runner
        from agentops.analyzer import OllamaAnalyzer

        prompts: list[str] = []
        if reply is None:
            reply = {"main_category": "resource", "category": "x", "confidence": 1}

        def fake_llm(analyzer, model, prompt):
            prompts.append(prompt)
            return reply if isinstance(reply, str) else json.dumps(reply)

        with tempfile.TemporaryDirectory() as tmp:
            indexed = Path(tmp) / "corpus.jsonl"
            indexed.write_text("".join(json.dumps(r) + "\n" for r in corpus or rows))
            with mock.patch.object(runner, "INDEXED_DATASET", indexed), \
                    mock.patch.object(OllamaAnalyzer, "_call_ollama", fake_llm), \
                    mock.patch.object(runner.RAGAllAnalyzer, "_call_ollama", fake_llm), \
                    contextlib.redirect_stdout(io.StringIO()):
                cfg = {"name": "t", "model": "m", "rag_enabled": True, **cfg}
                result = runner.Evaluator("unused").run(runner.EvalConfig(**cfg), rows)
        return result, prompts

    def _analyze_normally(self) -> tuple[list[str], str, object]:
        """The CLI/service path: plain OllamaAnalyzer. Returns prompts and output."""
        from agentops.analyzer import OllamaAnalyzer
        from agentops.evaluation_runner import Evaluator

        prompts: list[str] = []

        def fake_llm(analyzer, model, prompt):
            prompts.append(prompt)
            return json.dumps({"main_category": "resource", "category": "x"})

        out = io.StringIO()
        with mock.patch.object(OllamaAnalyzer, "_call_ollama", fake_llm), \
                contextlib.redirect_stdout(out):
            analysis = OllamaAnalyzer().analyze(Evaluator.to_cilog(_row(), 1))
        return prompts, out.getvalue(), analysis

    # -- memory ---------------------------------------------------------

    def test_fix_is_read_from_the_dataset_in_every_shape(self) -> None:
        fixes = {"described": {"description": "restart the agent", "code": "reboot"},
                 "coded": {"description": "", "code": "pod update"},
                 "text": "clear the cache", "none": None, "missing": ...}
        rows = []
        for record_id, fix in fixes.items():
            row = {"id": record_id, "main_category": "resource", "log_chunk": record_id,
                   "expected_response": "why"}
            if fix is not ...:
                row["fix"] = fix
            rows.append(row)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with contextlib.redirect_stdout(io.StringIO()):
                self.historical_fix.HistoricalFixRAG().load_from_jsonl(str(path))
        results = self.historical_fix.HistoricalFixRAG().retrieve("q", top_k=10)
        by_id = {r.source_ids[0]: r for r in results}
        self.assertEqual(
            {i: r.fix for i, r in by_id.items()},
            {"described": "restart the agent", "coded": "pod update",
             "text": "clear the cache", "none": "", "missing": ""})
        self.assertEqual(by_id["coded"].failure_log, "coded")
        self.assertEqual(by_id["coded"].fix_diff, "pod update")  # unchanged
        self.assertEqual(by_id["coded"].fix_description, "why")

    def test_fix_changes_neither_the_embedded_text_nor_the_id(self) -> None:
        without, with_fix = self._record("a"), self._record("a", fix="do this")
        self.assertEqual(with_fix.get_embed_text(), "FAILURE:\n<a>\n\nFIX:\nnotes <a>")
        self.assertEqual(without.get_embed_text(), with_fix.get_embed_text())
        expected = str(uuid.UUID(hashlib.md5(b"<a>notes <a>").hexdigest()))
        self.assertEqual((without.get_id(), with_fix.get_id()), (expected, expected))
        self.assertEqual(with_fix.to_payload()["fix"], "do this")

    def test_payloads_without_the_new_fields_read_as_empty(self) -> None:
        from qdrant_client.models import PointStruct

        self.client.upsert("historical_fixes", [PointStruct(
            id=str(uuid.uuid4()), vector=_vector(0.5),
            payload={"fix_description": "old", "category": "signing"})])
        [result] = self.historical_fix.HistoricalFixRAG().retrieve("q")
        self.assertEqual((result.failure_log, result.fix, result.source_ids), ("", "", []))

    # -- examples, limits, counts --------------------------------------

    def test_both_modes_write_past_failures_the_same_way(self) -> None:
        log = "x" * 50 + "y" * 300
        self._index("a", log=log, fix="rotate the certificate")
        expected = (f"[historical] Category: signing\nLog: {'y' * 300}\n"
                    "Notes: notes <a>\nFix: rotate the certificate")
        for cfg in ({}, {"rag_all": True}):
            _, [prompt] = self._evaluate([_row()], **cfg)
            self.assertIn(expected + "\n", _section(prompt, "=== RAG CONTEXT ===") + "\n", cfg)
            self.assertNotIn("xy", prompt)

    def test_there_is_no_fix_line_without_a_fix(self) -> None:
        self._index("a")
        for cfg in ({}, {"rag_all": True}):
            _, [prompt] = self._evaluate([_row()], **cfg)
            self.assertIn("Log: <a>\nNotes: notes <a>", prompt)
            self.assertNotIn("Fix:", _section(prompt, "=== RAG CONTEXT ==="))

    def test_over_the_limit_whole_examples_are_dropped_from_the_end(self) -> None:
        for i, similarity in enumerate((0.9, 0.8, 0.7)):
            self._index(f"h{i}", similarity=similarity, fix="f" * 200)
        for cfg, limit in (({}, "RAG_CONTEXT_MAX_CHARS"),
                           ({"rag_all": True}, "RAG_ALL_CONTEXT_MAX_CHARS")):
            full_result, [full] = self._evaluate([_row()], **cfg)
            sources = full_result["per_row"][0]["rag_sources"]
            self.assertEqual(full_result["per_row"][0]["rag_dropped"], 0)
            context = _section(full, "=== RAG CONTEXT ===")
            # Room for the first two historical examples and half of the third.
            cut = context.index("Log: <h2>") + 50
            with mock.patch.dict("os.environ", {limit: str(cut)}):
                result, [prompt] = self._evaluate([_row()], **cfg)
            [row] = result["per_row"]
            kept = _section(prompt, "=== RAG CONTEXT ===")
            self.assertEqual(kept, context[:context.index("[historical]", cut - 100)].rstrip(), cfg)
            self.assertNotIn("<h2>", kept)
            self.assertEqual(row["rag_sources"], sources[:2], cfg)
            self.assertEqual(row["rag_dropped"], len(sources) - 2, cfg)
            self.assertEqual(row["rag_context_chars"], len(kept))

    def test_default_limits(self) -> None:
        from agentops import analyzer, retrieval

        for cfg, limit in (({}, 8000), ({"rag_all": True}, 24000)):
            seen = []

            def spy(examples, max_chars):
                seen.append(max_chars)
                return retrieval.fit_context(examples, max_chars)

            with mock.patch.object(analyzer, "fit_context", spy):
                self._evaluate([_row()], **cfg)
            self.assertEqual(seen, [limit], cfg)

    def test_examples_per_module(self) -> None:
        for i in range(8):
            self._index(f"h{i}")
        self._index_other_modules(8)
        # signing routes to historical + platform.
        result, _ = self._evaluate([_row()])
        modules = [s["module"] for s in result["per_row"][0]["rag_sources"]]
        self.assertEqual(modules, ["historical"] * 3 + ["platform"])
        result, _ = self._evaluate([_row()], rag_all=True)
        modules = [s["module"] for s in result["per_row"][0]["rag_sources"]]
        self.assertEqual(modules, [m for m in ("historical", "platform", "conflict", "dependency")
                                   for _ in range(5)])
        sources = {s["module"]: s["source_ids"] for s in result["per_row"][0]["rag_sources"]}
        self.assertEqual(sources["dependency"], [])
        for module, prefix in (("historical", "h"), ("platform", "plat"), ("conflict", "conf")):
            self.assertTrue(sources[module][0].startswith(prefix), sources)

    # -- hint -----------------------------------------------------------

    def test_hint_counts_neighbors_and_breaks_ties_by_similarity(self) -> None:
        from agentops.analyzer import similar_failures_section

        def n(category: str, score: float) -> dict:
            return {"category": category, "score": score}

        section = similar_failures_section([
            n("signing", 0.5), n("resource", 0.9), n("signing", 0.8), n("resource", 0.1),
            n("dependency", 0.95)])
        self.assertEqual(section, (
            f"{HINT_TITLE}\n"
            "Categories of the 5 most similar past failures: resource x2, signing x2, dependency x1\n"
            "These may not match the current failure; the log takes precedence.\n\n"))
        self.assertEqual(similar_failures_section([]), "")

    def test_no_rag_has_no_hint_and_searches_nothing(self) -> None:
        self._index("n1")
        with mock.patch.object(self.client, "search", side_effect=AssertionError("searched")):
            result, [prompt] = self._evaluate([_row()], rag_enabled=False)
        [row] = result["per_row"]
        self.assertEqual(result["hard_errors"], 0)
        self.assertNotIn("HINT", prompt)
        self.assertNotIn(HINT_TITLE, prompt)
        self.assertNotIn("RAG CONTEXT", prompt)
        self.assertEqual((row["hint_neighbors"], row["rag_sources"], row["rag_dropped"]), ([], [], 0))

    def test_hint_comes_before_the_context_in_every_rag_mode(self) -> None:
        # With themselves: dependency 2 more. Without: signing 2, resource 1.
        self._index("self", "dependency", 0.99, log=QUERY_LOG + " <self>")
        self._index("twin", "dependency", 0.98, log=QUERY_LOG + " <twin>")
        self._index("n1", "resource", 0.9)
        self._index("n2", "signing", 0.6)
        self._index("n3", "signing", 0.5)
        rows = [_row("self"), _row("twin")]
        for cfg in ({}, {"router": "keyword"}, {"router": "oracle"}, {"rag_all": True}):
            result, [prompt] = self._evaluate(rows[:1], corpus=rows, **cfg)
            [row] = result["per_row"]
            self.assertIn("the 3 most similar past failures: signing x2, resource x1\n", prompt, cfg)
            self.assertLess(prompt.index(HINT_TITLE), prompt.index("=== RAG CONTEXT ==="))
            self.assertNotIn("ONTOLOGY", prompt)
            self.assertNotIn("Pattern-based", prompt)
            self.assertEqual(row["hint_neighbors"], [
                {"id": "n1", "category": "resource", "score": 0.9},
                {"id": "n2", "category": "signing", "score": 0.6},
                {"id": "n3", "category": "signing", "score": 0.5}], cfg)
            self.assertTrue(row["rag_sources"], cfg)
            used = {i for s in row["rag_sources"] for i in s["source_ids"]}
            self.assertFalse(used & {"self", "twin"}, cfg)
            self.assertNotIn("<self>", prompt)
            self.assertNotIn("<twin>", prompt)

    def test_knn_vote_and_hint_share_one_search(self) -> None:
        self._index("n1", "resource", 0.9)
        real = self.historical_fix.HistoricalFixRAG.retrieve
        searches = []

        def spy(rag, query, category=None, platform=None, top_k=5):
            searches.append((query, category, platform, top_k))
            return real(rag, query, category=category, platform=platform, top_k=top_k)

        with mock.patch.object(self.historical_fix.HistoricalFixRAG, "retrieve", spy):
            self._evaluate([_row()])
        unfiltered = [s for s in searches if s[1] is None]
        self.assertEqual(unfiltered, [(QUERY_LOG, None, None, 5)])

    def test_oracle_routes_on_the_label_and_hints_from_the_neighbors(self) -> None:
        self._index("other", "resource", 0.9)
        self._index("true", "signing", 0.2)
        result, [prompt] = self._evaluate([_row(category="signing")], router="oracle")
        [row] = result["per_row"]
        self.assertEqual(row["guessed_category"], "signing")
        self.assertIn("2 most similar past failures: resource x1, signing x1\n", prompt)
        context = _section(prompt, "=== RAG CONTEXT ===")
        self.assertIn("<true>", context)
        self.assertNotIn("<other>", context)

    def test_no_results_is_not_an_error(self) -> None:
        # Empty collections (dependency is not queried for signing).
        result, [prompt] = self._evaluate([_row()])
        self.assertEqual(result["hard_errors"], 0, result["per_row"])
        self.assertNotIn(HINT_TITLE, prompt)
        self.assertNotIn("RAG CONTEXT", prompt)

    # -- errors -----------------------------------------------------------

    def _assert_hard_error_without_llm(self, cfgs, message: str) -> None:
        for cfg in cfgs:
            result, prompts = self._evaluate([_row()], **cfg)
            self.assertEqual((result["hard_errors"], prompts), (1, []), cfg)
            [row] = result["per_row"]
            self.assertIn(message, row["error"], cfg)

    def test_module_error_is_a_hard_error_only_in_the_evaluation(self) -> None:
        self._index("n1")
        with mock.patch.object(self.platform.PlatformKnowledgeRAG, "retrieve",
                               side_effect=RuntimeError("module down")):
            self._assert_hard_error_without_llm(({}, {"rag_all": True}), "module down")
            prompts, printed, analysis = self._analyze_normally()
        self.assertEqual((len(prompts), analysis.main_category), (1, "resource"))
        self.assertIn("RAG platform atlandı: module down", printed)
        self.assertIn("Notes: notes <n1>", prompts[0])

    def test_qdrant_error_is_a_hard_error_only_in_the_evaluation(self) -> None:
        with mock.patch.object(self.client, "search", side_effect=ConnectionError("refused")):
            self._assert_hard_error_without_llm(
                ({}, {"router": "keyword"}, {"router": "oracle"}, {"rag_all": True}), "refused")
            prompts, printed, analysis = self._analyze_normally()
        self.assertEqual((len(prompts), analysis.main_category), (1, "resource"))
        self.assertIn("RAG kNN router atlandı", printed)
        self.assertNotIn(HINT_TITLE, prompts[0])

    def test_zero_vector_is_a_hard_error_only_in_the_evaluation(self) -> None:
        self._index("n1")
        self.vectors[QUERY_LOG] = [0.0] * 768  # what embed_text returns on failure
        self._assert_hard_error_without_llm(
            ({}, {"router": "keyword"}, {"rag_all": True}), "embedding failed")
        prompts, _, analysis = self._analyze_normally()
        self.assertEqual((len(prompts), analysis.main_category), (1, "resource"))

    def test_without_a_query_embedding_rag_is_skipped_with_one_warning(self) -> None:
        self._index("n1")
        self.vectors[QUERY_LOG] = [0.0] * 768
        with mock.patch.object(self.client, "search", side_effect=AssertionError("searched")):
            [prompt], printed, analysis = self._analyze_normally()
        self.assertEqual(printed.count("atlandı"), 1, printed)
        self.assertIn("RAG atlandı", printed)
        self.assertNotIn(HINT_TITLE, prompt)
        self.assertNotIn("RAG CONTEXT", prompt)
        self.assertEqual(analysis.main_category, "resource")

    def test_an_embedding_lost_midway_also_skips_the_whole_rag(self) -> None:
        self._index("n1")
        with mock.patch.object(self.platform, "embed_text", lambda text: [0.0] * 768):
            [prompt], printed, _ = self._analyze_normally()  # signing: historical + platform
            self._assert_hard_error_without_llm(({}, {"rag_all": True}), "embedding failed")
        self.assertEqual(printed.count("atlandı"), 1, printed)
        self.assertNotIn(HINT_TITLE, prompt)
        self.assertNotIn("<n1>", prompt)

    def test_records_without_an_embedding_are_never_written(self) -> None:
        from agentops.retrieval import EmbeddingError

        platform = lambda name: self.platform.PlatformRecord(
            title=name, error_pattern="e", explanation="x", fix="f", platform="ios",
            tool="xcode", tool_version="", source="jenkins")
        conflict = lambda name: self.conflict.ConflictRecord(
            conflict_snippet=name, resolution="r", resolved_snippet="", conflict_type="semantic",
            file_type="other", platform="ios", explanation="x")
        dependency = lambda name: self.dependency.DependencyRecord(
            package_name=name, error_pattern="e", resolution="r", manifest_type="spm",
            platform="ios", example_fix="")
        self.vectors["<bad>"] = [0.0] * 768
        for rag, record in ((self.historical_fix.HistoricalFixRAG(), self._record),
                            (self.platform.PlatformKnowledgeRAG(), platform),
                            (self.conflict.ConflictResolutionRAG(), conflict),
                            (self.dependency.DependencyRAG(), dependency)):
            good, bad = record("good"), record("<bad>")
            for write in (lambda: rag.index(bad), lambda: rag.index_batch([good, bad])):
                with self.assertRaisesRegex(EmbeddingError, rag.collection_name):
                    write()
                self.assertEqual(rag.count(), 0, rag.collection_name)
            with contextlib.redirect_stdout(io.StringIO()):
                rag.index_batch([good])
            self.assertEqual(rag.count(), 1)

    def test_a_failed_promote_keeps_the_pending_record(self) -> None:
        from fastapi import HTTPException

        from agentops import feedback_service as service
        from agentops.rag import pending_store

        for attr, value in (("QdrantClient", lambda **kwargs: self.client),
                            ("embed_text", lambda text: _vector(1.0))):
            patcher = mock.patch.object(pending_store, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        store = pending_store.PendingStore()
        request = service.FeedbackRequest(run_id=7, status="merged", pr_title="the fix")
        with contextlib.redirect_stdout(io.StringIO()):
            store.write(pending_store.PendingRecord(
                run_id=7, pipeline_name="p", branch="b", platform="ios", commit_sha="c",
                main_category="signing", category="x", root_cause="r", explanation="e",
                suggestion="s", confidence=1.0, failure_chunk="<promoted>"))
            self.vectors["<promoted>"] = [0.0] * 768

            with self.assertRaises(HTTPException) as caught:
                service.receive_feedback(request)
            self.assertEqual(caught.exception.status_code, 503)
            self.assertIn("run_id=7", caught.exception.detail)
            self.assertIn("embedding failed", caught.exception.detail)

            result = service.promote_by_run_id(7)
            self.assertIs(result["promoted"], False)
            self.assertIn("embedding failed", result["message"])

            self.assertIsNotNone(store.get_by_run_id(7))
            self.assertEqual(self.historical_fix.HistoricalFixRAG().count(), 0)

            self.vectors["<promoted>"] = _vector(0.5)
            self.assertTrue(service.receive_feedback(request).promoted)
            self.assertIsNone(store.get_by_run_id(7))

    # -- result rows ------------------------------------------------------

    def test_rows_carry_the_model_text_untruncated(self) -> None:
        reply = {"main_category": "signing", "category": "x", "confidence": 1,
                 "root_cause": "r" * 5000, "explanation": "e" * 5000, "suggestion": "ş\n" * 900}
        for cfg in ({"rag_enabled": False}, {"rag_all": True}, {}):
            result, _ = self._evaluate([_row()], reply=reply, **cfg)
            [row] = result["per_row"]
            for key in ("root_cause", "explanation", "suggestion"):
                self.assertEqual(row[key], reply[key], (cfg, key))

    def test_unusable_replies_leave_only_the_models_own_text(self) -> None:
        # Not JSON: the pattern fallback's text is not the model's.
        result, _ = self._evaluate([_row()], reply="no json here", rag_enabled=False)
        [row] = result["per_row"]
        self.assertTrue(row["parse_fallback"])
        self.assertEqual((row["root_cause"], row["explanation"], row["suggestion"]), ("", "", ""))
        # JSON that fails validation: still what the model wrote.
        result, _ = self._evaluate(
            [_row()], reply={"root_cause": "why", "suggestion": ["a", "b"]}, rag_enabled=False)
        [row] = result["per_row"]
        self.assertTrue(row["parse_fallback"])
        self.assertEqual((row["root_cause"], row["suggestion"]), ("why", '["a", "b"]'))


if __name__ == "__main__":
    unittest.main()
