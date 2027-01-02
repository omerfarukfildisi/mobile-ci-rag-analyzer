"""Excerpts from full GitHub Actions logs and the runner's full-log mode.
Every log here is hand-written. No network, no Qdrant, a fake LLM."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentops import evaluation_runner as runner
from agentops.analyzer import OllamaAnalyzer

CHECKOUT = """\
##[group]Run actions/checkout@v4
with:
  fetch-depth: 1
##[endgroup]
Syncing repository: acme/app
warning: an earlier step could not find a cached error report"""

BUILD_HEADER = """\
##[group]Run ./gradlew assembleDebug
./gradlew assembleDebug
shell: /bin/bash -e {0}
env:
  ON_ERROR_TOKEN: header-only
##[endgroup]"""

UPLOAD = """\
##[group]Run actions/upload-artifact@v4
with:
  name: error-reports
##[endgroup]
Artifact error-reports has been successfully uploaded! Final size is 812 bytes."""

CLEANUP = """\
Post job cleanup.
[command]/usr/bin/git config --local --unset-all http.https://github.com/.extraheader
fatal: could not read config: error ignored during cleanup
Cleaning up orphan processes
Terminate orphan process: pid (4242) (java) failed"""

AFTER_STEP = ("upload-artifact", "successfully uploaded", "Post job cleanup", "orphan", "extraheader")


def _log(*parts: str) -> str:
    return "\n".join(parts) + "\n"


def _stamped(log: str) -> str:
    """As in a downloaded log: BOM first, then a timestamp on every line."""
    return "\ufeff" + "".join(
        f"2027-01-02T10:00:{i % 60:02d}.1234567Z {line}\n" for i, line in enumerate(log.splitlines()))


def _chunk(log: str) -> str:
    return OllamaAnalyzer()._extract_failure_chunk(log)


class FailedStepTest(unittest.TestCase):
    def _assert_only_the_step(self, chunk: str, *expected: str) -> None:
        for text in expected:
            self.assertIn(text, chunk)
        for text in AFTER_STEP + ("Syncing repository", "header-only"):
            self.assertNotIn(text, chunk)

    def test_artifact_and_cleanup_lines_after_the_failed_step_are_left_out(self) -> None:
        log = _log(CHECKOUT, BUILD_HEADER, "> Task :app:compileDebugKotlin FAILED",
                   "e: Main.kt:12:5 Unresolved reference: Foo",
                   "##[error]Process completed with exit code 1.", UPLOAD, CLEANUP)
        for text in (log, _stamped(log)):
            self._assert_only_the_step(
                _chunk(text), "Unresolved reference: Foo", "Process completed with exit code 1.")
        self.assertEqual(_chunk(log), (
            "> Task :app:compileDebugKotlin FAILED\n"
            "e: Main.kt:12:5 Unresolved reference: Foo\n"
            "##[error]Process completed with exit code 1."))

    def test_the_step_ends_at_its_last_error_line(self) -> None:
        log = _log(CHECKOUT, BUILD_HEADER, "##[error]Main.swift:3:1: cannot find 'Foo' in scope",
                   "between", "##[error]Process completed with exit code 65.", "after the last error",
                   UPLOAD, "##[error]a later step failed too", CLEANUP)
        chunk = _chunk(log)
        self._assert_only_the_step(chunk, "cannot find 'Foo'", "between", "exit code 65.")
        self.assertNotIn("after the last error", chunk)
        self.assertNotIn("a later step", chunk)

    def test_step_timeout(self) -> None:
        log = _log(CHECKOUT, BUILD_HEADER, "Waiting for the emulator to boot",
                   "##[error]The action 'Run tests' has timed out after 30 minutes.", UPLOAD, CLEANUP)
        self._assert_only_the_step(_chunk(log), "Waiting for the emulator", "has timed out after 30")

    def test_cancellation(self) -> None:
        log = _log(CHECKOUT, BUILD_HEADER, "> Task :app:lint",
                   "##[error]The operation was canceled.", CLEANUP)
        self._assert_only_the_step(_chunk(log), "> Task :app:lint", "The operation was canceled.")

    def test_orphan_cleanup_alone_also_ends_the_step(self) -> None:
        log = _log(BUILD_HEADER, "boom", "##[error]The operation was canceled.",
                   "Cleaning up orphan processes", "##[error]late")
        self.assertEqual(_chunk(log), "boom\n##[error]The operation was canceled.")

    def test_error_without_a_step_header_starts_at_the_top(self) -> None:
        log = _log("Requested labels: macos-15", "Job is about to start",
                   "##[error]No space left on device", CLEANUP)
        self.assertEqual(_chunk(log), (
            "Requested labels: macos-15\nJob is about to start\n##[error]No space left on device"))

    def test_error_inside_an_unclosed_header_is_kept(self) -> None:
        log = _log(CHECKOUT, "##[group]Run ./build.sh", "./build.sh",
                   "##[error]Unable to start the shell", "##[endgroup]", CLEANUP)
        self.assertEqual(_chunk(log), "./build.sh\n##[error]Unable to start the shell")

    def test_other_groups_in_the_step_do_not_start_it(self) -> None:
        log = _log(BUILD_HEADER, "first output", "##[group]Resolve packages", "inside",
                   "##[endgroup]", "##[error]boom")
        self.assertEqual(_chunk(log).splitlines()[0], "first output")

    def test_timestamps_bom_and_ansi_do_not_hide_the_markers(self) -> None:
        red, reset = "\x1b[31;1m", "\x1b[0m"
        lines = _log(CHECKOUT, BUILD_HEADER, f"{red}e: Unresolved reference: Foo{reset}",
                     f"{red}##[error]{reset}Process completed with exit code 1.", UPLOAD, CLEANUP)
        for log in (lines, _stamped(lines), lines.replace("##[group]", f"{red}##[group]"),
                    _stamped(lines).replace("\n", "\r\n"),
                    "\ufeff##[error]first line" + "\n" + CLEANUP):
            chunk = _chunk(log)
            self.assertIn("##[error]", chunk)
            for text in AFTER_STEP + ("Syncing repository",):
                self.assertNotIn(text, chunk)

    def test_long_compiler_commands_do_not_push_the_error_out(self) -> None:
        command = "    clang -x objective-c " + "-I/very/long/include/path " * 400
        log = _log(CHECKOUT, BUILD_HEADER, "Main.m:7:9: error: 'Foo.h' file not found",
                   *[command] * 6, "##[error]Process completed with exit code 65.", CLEANUP)
        chunk = _chunk(log)
        self._assert_only_the_step(chunk, "'Foo.h' file not found", "exit code 65.")
        self.assertIn(command[:300] + " …\n", chunk)
        self.assertNotIn(command[:301], chunk)
        self.assertLessEqual(len(chunk), 3500)

    def test_lines_up_to_300_characters_stay_whole(self) -> None:
        log = _log("x" * 300, "y" * 301, "##[error]boom")
        self.assertEqual(_chunk(log), "x" * 300 + "\n" + "y" * 300 + " …\n##[error]boom")

    def test_the_old_rule_still_applies_inside_the_step(self) -> None:
        filler = [f"line {i}" for i in range(100)]
        chunk = _chunk(_log(BUILD_HEADER, *filler, "##[error]boom", CLEANUP))
        self.assertEqual(chunk, "\n".join(filler[80:] + ["##[error]boom"]))  # 20 lines before a hit
        chunk = _chunk(_log(BUILD_HEADER, *["error: " + "z" * 200] * 100, "##[error]boom"))
        self.assertEqual(len(chunk), 3500)
        self.assertTrue(chunk.endswith("##[error]boom"))


class OtherLogsTest(unittest.TestCase):
    def test_logs_without_an_error_line_give_the_old_result(self) -> None:
        filler = [f"line {i}" for i in range(300)]
        hit = list(filler)
        hit[150] = "ERROR: script returned exit code 1"
        long_line = "error: " + "w" * 1000
        expected = {
            "": "",
            "\n".join(filler): "\n".join(filler[80:])[-3500:],           # no marker: the tail
            "\n".join(hit): "\n".join(hit[130:191]),                     # 20 before, 40 after
            long_line: long_line,                                        # not shortened
            "error: " + "v" * 9000: "v" * 3500,
            # GitHub markers without an ##[error] line, and one in mid-line.
            _log(BUILD_HEADER, "failed", CLEANUP): _log(BUILD_HEADER, "failed", CLEANUP).strip(),
            "echo '##[error]x'\n" + CLEANUP: "echo '##[error]x'\n" + CLEANUP,
        }
        for log, chunk in expected.items():
            self.assertEqual(_chunk(log), chunk, log[:60])


class FullLogModeTest(unittest.TestCase):
    REPLY = {"main_category": "resource", "category": "x", "confidence": 1}

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.dataset = self.dir / "set.jsonl"
        self.prompts: list[str] = []
        env = mock.patch.dict("os.environ")
        env.start()
        self.addCleanup(env.stop)

    @staticmethod
    def _row(record_id: str, **fields) -> dict:
        return {"id": record_id, "main_category": "signing", "log_chunk": f"excerpt of {record_id}",
                "error_message": "SECRET-message", "root_cause": "SECRET-root",
                "ground_truth_rca": "SECRET-rca", "expected_response": "SECRET-response",
                "fix": {"description": "SECRET-fix", "code": "SECRET-code"},
                "metadata": {"platform": "ios", "error_type": "SECRET-type"}, **fields}

    def _run(self, rows: list[dict], reply: dict | str | Exception | None = None, **cfg) -> dict:
        reply = self.REPLY if reply is None else reply

        def fake_llm(analyzer, model, prompt):
            self.prompts.append(prompt)
            if isinstance(reply, Exception):
                raise reply
            return reply if isinstance(reply, str) else json.dumps(reply)

        self.dataset.write_text("".join(json.dumps(r) + "\n" for r in rows))
        cfg = {"name": "t", "model": "m", "rag_enabled": False, **cfg}
        with mock.patch.object(OllamaAnalyzer, "_call_ollama", fake_llm), \
                contextlib.redirect_stdout(io.StringIO()):
            return runner.Evaluator(str(self.dataset)).run(runner.EvalConfig(**cfg), rows)

    def test_full_reads_the_file_next_to_the_dataset(self) -> None:
        (self.dir / "logs").mkdir()
        log = _stamped(_log(CHECKOUT, BUILD_HEADER, "the real failure ş",
                            "##[error]Process completed with exit code 1.", UPLOAD, CLEANUP))
        (self.dir / "logs" / "a.txt").write_text(log, encoding="utf-8")
        result = self._run([self._row("a", full_log="logs/a.txt")], log_source="full")
        [row], [prompt] = result["per_row"], self.prompts
        self.assertEqual((result["log_source"], result["hard_errors"]), ("full", 0))
        self.assertIn("the real failure ş", row["failure_chunk"])
        self.assertIn(f"Failure Chunk:\n{row['failure_chunk']}\n\n", prompt)
        self.assertNotIn("excerpt of a", prompt)
        self.assertNotIn("orphan", prompt)
        self.assertEqual(row["raw_log_chars"], len(log))

    def test_labels_and_solutions_never_reach_the_prompt(self) -> None:
        (self.dir / "a.txt").write_text("error: boom")
        for source in runner.LOG_SOURCES:
            self._run([self._row("a", full_log="a.txt")], log_source=source)
        self.assertEqual(len(self.prompts), 2)
        for prompt in self.prompts:
            self.assertNotIn("SECRET", prompt)

    def test_a_missing_or_empty_log_stops_the_run_before_any_call(self) -> None:
        (self.dir / "good.txt").write_text("error: boom")
        (self.dir / "empty.txt").write_text(" \n")
        rows = [self._row("good", full_log="good.txt"), self._row("no-field"),
                self._row("null", full_log=None), self._row("gone", full_log="gone.txt"),
                self._row("empty", full_log="empty.txt"), self._row("folder", full_log=".")]
        with mock.patch("agentops.openrouter.OpenRouterClient",
                        side_effect=AssertionError("client created")), \
                self.assertRaises(runner.FullLogError) as caught:
            self._run(rows, log_source="full", backend="openrouter")
        self.assertEqual(self.prompts, [])
        message = str(caught.exception)
        for record_id in ("no-field", "null", "gone", "empty", "folder"):
            self.assertIn(f"  {record_id}: ", message)
        self.assertNotIn("  good: ", message)

        argv = ["evaluation_runner", "--dataset", str(self.dataset), "--limit", "0",
                "--rag", "off", "--log-source", "full", "--out", str(self.dir / "out.json")]
        with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as stopped:
            runner.main()
        self.assertIn("gone", str(stopped.exception.code))  # a message means exit status 1
        self.assertFalse((self.dir / "out.json").exists())

    def test_excerpt_is_the_default_and_ignores_full_log(self) -> None:
        with mock.patch.object(sys, "argv", ["evaluation_runner"]):
            self.assertEqual(runner.parse_args().log_source, "excerpt")
        result = self._run([self._row("a", full_log="gone.txt")])
        [row] = result["per_row"]
        self.assertEqual(result["log_source"], "excerpt")
        self.assertEqual(row["failure_chunk"], "excerpt of a")
        self.assertEqual(row["raw_log_chars"], len("excerpt of a"))
        with self.assertRaises(ValueError):
            self._run([self._row("a")], log_source="both")

    def test_leave_one_out_still_compares_log_chunks(self) -> None:
        (self.dir / "a.txt").write_text("error: boom")
        row = self._row("a", full_log="a.txt", log_chunk="same")
        corpus = self.dir / "corpus.jsonl"
        corpus.write_text("".join(json.dumps(r) + "\n" for r in (
            self._row("twin", log_chunk="same"), self._row("other", log_chunk="error: boom"))))
        with mock.patch.object(runner, "INDEXED_DATASET", corpus):
            result = self._run([row], log_source="full")
        self.assertEqual(result["per_row"][0]["excluded_ids"], ["a", "twin"])

    def test_raw_response_is_written_even_when_it_is_not_json(self) -> None:
        for reply in ("not json " + "x" * 5000, '{"main_category": "signing"}'):
            [row] = self._run([self._row("a")], reply=reply)["per_row"]
            self.assertEqual(row["raw_response"], reply)
            self.assertEqual(row["failure_chunk"], "excerpt of a")

    def test_raw_response_is_empty_without_a_reply(self) -> None:
        rows = [self._row("a"), self._row("b")]
        for row in self._run(rows, reply=ConnectionError("down"))["per_row"]:
            self.assertEqual(row["raw_response"], "")
        # A hard error keeps the other new fields.
        with mock.patch("agentops.openrouter.OpenRouterClient") as client:
            client.return_value.complete.side_effect = RuntimeError("OpenRouter 400")
            result = self._run(rows, backend="openrouter")
        self.assertEqual(result["hard_errors"], 2)
        for row in result["per_row"]:
            self.assertEqual(row["raw_response"], "")
            self.assertEqual(row["failure_chunk"], f"excerpt of {row['id']}")
            self.assertEqual(row["raw_log_chars"], len("excerpt of a"))


if __name__ == "__main__":
    unittest.main()
