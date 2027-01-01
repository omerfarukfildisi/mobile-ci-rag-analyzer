"""Tests for the "label" gt-mode. No model, Ollama or network needed."""

from __future__ import annotations

import sys
import types
import unittest
from unittest import mock


def _stub(name: str, **attrs: object) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


# The runner imports the model client at module level. Stub it for the import
# only, so the tests run without requests, pydantic or Ollama.
with mock.patch.dict(sys.modules, {
    "requests": _stub("requests"),
    "agentops.analyzer": _stub("agentops.analyzer", OllamaAnalyzer=object),
    "agentops.log_models": _stub("agentops.log_models", CiLog=object),
}):
    from agentops.evaluation_runner import EvalConfig, Evaluator, parse_args

# The legacy heuristic says "signing" for this row, the label says otherwise.
ROW = {
    "id": "test-001",
    "metadata": {"error_type": "codesign_error"},
    "main_category": "resource",
}


class LabelGtModeTest(unittest.TestCase):
    def test_reads_main_category_field(self) -> None:
        self.assertEqual(Evaluator.gt_main_category_legacy(ROW), "signing")
        self.assertEqual(Evaluator.gt_main_category(ROW, "label"), "resource")

    def test_missing_field_is_an_error(self) -> None:
        row = {k: v for k, v in ROW.items() if k != "main_category"}
        with self.assertRaisesRegex(ValueError, "test-001"):
            Evaluator.gt_main_category(row, "label")

    def test_label_is_the_python_default(self) -> None:
        self.assertEqual(Evaluator.gt_main_category(ROW), "resource")
        self.assertEqual(EvalConfig(name="t", model="m", rag_enabled=False).gt_mode, "label")

    def test_label_is_the_cli_default(self) -> None:
        with mock.patch.object(sys, "argv", ["evaluation_runner"]):
            self.assertEqual(parse_args().gt_mode, "label")


if __name__ == "__main__":
    unittest.main()
