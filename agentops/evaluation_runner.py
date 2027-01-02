from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .analyzer import OllamaAnalyzer
from .log_models import CiLog
from .loo import exclude_source_ids, ids_to_exclude
from .retrieval import RetrievalError, format_historical, rag_source, strict_retrieval


# The only file the collections are seeded from (tools/seed_collections.py).
INDEXED_DATASET = Path(__file__).parent / "data" / "dataset.jsonl"

LOG_SOURCES = ("excerpt", "full")


@dataclass
class EvalConfig:
    name: str
    model: str
    rag_enabled: bool
    rag_all: bool = False
    think: bool | None = None
    gt_mode: str = "label"
    loo: bool = True
    backend: str = "ollama"
    provider: str = ""
    router: str = "knn"  # RAG-Routing only
    log_source: str = "excerpt"  # "full" reads the file in each record's full_log


class FullLogError(ValueError):
    """A record of a full-log run has no usable log file."""


class EvalAnalyzer(OllamaAnalyzer):
    """Evaluation-only analyzer.

    Keeps production defaults intact while allowing eval-only knobs
    (e.g., think=false for reasoning models that otherwise fill only
    the `thinking` field).
    """

    def __init__(self, *args: Any, think: bool | None = None, client: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.eval_think = think
        self.strict_retrieval = True  # a failed search is a hard error, not a warning
        self.client = client  # OpenRouterClient, or None for Ollama
        self.reset_metrics()
        # Wrap the bound methods so subclasses' overrides are timed too.
        build_rag_context, call_ollama = self._build_rag_context, getattr(self, "_call_ollama", None)

        def timed_rag(*a: Any, **kw: Any) -> str:
            started = time.perf_counter()
            context = build_rag_context(*a, **kw)
            self.metrics["retrieval_sec"] = time.perf_counter() - started
            self.metrics["rag_context_chars"] = len(context)
            return context

        def timed_llm(model: str, prompt: str) -> str:
            started = time.perf_counter()
            if self.client is None:
                text = call_ollama(model, prompt)
                self.metrics["llm_sec"] = time.perf_counter() - started
                usage = getattr(self, "last_usage", {})
                self.metrics["prompt_tokens"] = usage.get("prompt_eval_count")
                self.metrics["completion_tokens"] = usage.get("eval_count")
                return text
            try:
                text, meta = self.client.complete(prompt)
            except Exception as e:
                # analyze() turns any exception into an ontology fallback; keep
                # it so the runner can count a hard error instead.
                self.llm_error = e
                raise
            self.metrics.update(meta)
            return text

        self._build_rag_context = timed_rag
        self._call_ollama = timed_llm

    def reset_metrics(self) -> None:
        self.metrics: dict[str, Any] = {
            "retrieval_sec": None, "llm_sec": None,
            "prompt_tokens": None, "completion_tokens": None,
            "rag_context_chars": 0,
        }
        self.last_usage: dict[str, Any] = {}
        self.llm_error: Exception | None = None
        self.fell_back = False
        self._reset_routing()

    def _ontology_fallback(self, log: CiLog):
        self.fell_back = True
        return super()._ontology_fallback(log)


class RAGAllAnalyzer(EvalAnalyzer):
    """Evaluation analyzer that bypasses routing and queries ALL RAG modules."""

    def __init__(self, *args: Any, think: bool | None = None, **kwargs: Any) -> None:
        super().__init__(*args, think=think, **kwargs)
        self.rag_all_mode = True

    def _build_rag_context(self, guessed_category: str, query: str, log: "CiLog") -> str:
        enabled = os.getenv("ENABLE_RAG_ROUTING", "1").lower() not in {"0", "false", "no"}
        if not enabled:
            return ""
        try:
            from .rag.router import RAGRouter
        except Exception as e:
            self._retrieval_failed("RAG import", e)
            return ""
        try:
            with strict_retrieval(self.strict_retrieval):
                router = RAGRouter(
                    es_url=os.getenv("ES_URL", "http://localhost:9200"),
                )
                self._search_neighbors(router.historical, query, "RAG benzer hata araması")
                # RAG-All baseline: no routing — query every module with mild
                # context. Should be a middle-ground between No-RAG (no help)
                # and RAG-Routing (targeted, filtered help).
                top_k = int(os.getenv("RAG_ALL_TOP_K", "5"))
                examples: list[tuple[str, dict]] = []
                # RAG-All baseline: query EVERY module (including dependency) with
                # NO category/platform filtering and a generous top_k. This is the
                # honest "throw everything at the prompt" comparison: high recall,
                # high noise, no routing logic.
                for module, retriever, formatter in [
                    ("historical",  lambda: router.historical.retrieve(query=query, category=None, platform=None, top_k=top_k), format_historical),
                    ("platform",    lambda: router.platform.retrieve(query=query, platform=None, top_k=top_k),                  lambda r: f"[platform] {r.title}: {r.fix}"),
                    ("conflict",    lambda: router.conflict.retrieve(query=query, platform=None, top_k=top_k),                  lambda r: f"[conflict] {r.conflict_type}: {r.resolution}"),
                    ("dependency",  lambda: router.dependency.retrieve(query=query, platform=None, top_k=top_k),                lambda r: f"[dependency] {r.package_name}: {r.resolution}"),
                ]:
                    try:
                        for r in retriever():
                            examples.append((formatter(r), rag_source(module, r)))
                    except Exception as e:
                        self._retrieval_failed(f"RAG {module}", e)
                return self._fit_examples(
                    examples, int(os.getenv("RAG_ALL_CONTEXT_MAX_CHARS", "24000")))
        except RetrievalError:
            raise
        except Exception as e:
            self._retrieval_failed("RAG-All routing", e)
            return ""

    def _call_ollama(self, model: str, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
            "options": {
                "temperature": float(os.getenv("OLLAMA_TEMPERATURE", "0.1")),
                "num_predict": int(os.getenv("OLLAMA_NUM_PREDICT", "180")),
            },
        }
        if os.getenv("OLLAMA_FORCE_JSON", "1").lower() not in {"0", "false", "no"}:
            payload["format"] = "json"
        if self.eval_think is not None:
            payload["think"] = self.eval_think

        resp = requests.post(url, json=payload, timeout=300)
        resp.raise_for_status()
        data = resp.json()
        self.last_usage = data
        return data.get("response", "").strip()


class Evaluator:
    def __init__(self, dataset_path: str) -> None:
        self.dataset_path = Path(dataset_path)

    def load_rows(self, limit: int) -> list[dict[str, Any]]:
        rows = [json.loads(line) for line in self.dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if limit > 0:
            rows = rows[:limit]
        return rows

    def load_full_logs(self, rows: list[dict[str, Any]]) -> list[str]:
        """The log of each row, from its full_log path relative to the dataset
        file. Raises FullLogError naming every record without a usable file."""
        logs, problems = [], []
        for i, row in enumerate(rows, start=1):
            name, text, problem = row.get("full_log"), "", ""
            if not name:
                problem = "no full_log field"
            else:
                path = self.dataset_path.parent / str(name)
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError as e:
                    problem = f"cannot read {path}: {e.strerror}"
                else:
                    if not text.strip():
                        problem = f"{path} is empty"
            if problem:
                problems.append(f"  {row.get('id', f'row-{i}')}: {problem}")
            logs.append(text)
        if problems:
            raise FullLogError("full log missing, nothing was run:\n" + "\n".join(problems))
        return logs

    @staticmethod
    def _measurements(metrics: dict[str, Any], total: float) -> dict[str, Any]:
        out = dict(metrics)
        out["total_sec"] = total
        for key in ("retrieval_sec", "llm_sec", "total_sec"):
            if out[key] is not None:
                out[key] = round(out[key], 3)
        return out

    @staticmethod
    def gt_main_category_legacy(row: dict[str, Any]) -> str:
        # Explicit overrides for error_types that defeat keyword matching.
        # These are aligned with each row's actual `root_cause` semantics so
        # the heuristic GT does not penalise correct model predictions.
        _OVERRIDES: dict[str, str] = {
            "export_failed": "signing",
            # Agent / daemon / process termination → resource events
            "agent_connection_drop": "resource",
            "agent_channel_disconnected": "resource",
            "gradle_daemon_connection_error": "resource",
            "gradle_r8_hung_no_progress": "resource",
            "gradle_journal_lock_contention": "resource",
            "gradle_daemon_jvm_crash_during_d8_dexing": "resource",
            "gradle_cache_lock_timeout_concurrent_build": "resource",
            "manual_abort_gradle_clean": "resource",
            "manual_abort_before_gradle": "resource",
            "manual_abort_during_r8_minification": "resource",
            "kotlin_daemon_crash_on_manual_abort": "resource",
            "upstream_pipeline_cancelled_during_gradle_build": "resource",
            "jenkins_agent_offline_cleanup_plus_ai_review_http500": "resource",
            "git_fetch_disconnect_during_large_clone": "resource",
            # Build/compile-time failures that surface during a merge/branch stage
            "manifest_merger_duplicate_deeplink_destination": "build_artifact",
            "compose_parameter_not_found_breaking_api_change": "build_artifact",
            "git_checkout_null_branch": "build_artifact",
            "branch_not_found": "build_artifact",
            "fastlane_scheme_resolution_failure": "build_artifact",
            "archive_failed_swiftformat_only": "build_artifact",
        }

        md = row.get("metadata", {})
        err = str(md.get("error_type", "")).lower()
        stage = str(md.get("failed_stage", "")).lower()
        root = str(row.get("root_cause", "")).lower()

        if err in _OVERRIDES:
            return _OVERRIDES[err]

        if "merge_conflict" in err or "non_fast_forward" in err:
            return "merge_conflict"
        if any(k in err for k in ["sign", "provision", "keystore"]):
            return "signing"
        if any(k in root for k in ["provisioning_profile", "signing_identity"]):
            return "signing"
        if any(k in err for k in ["auth", "credential", "token", "permission"]):
            return "authentication"
        if any(k in err for k in ["dependency", "spm", "pod", "version_conflict"]):
            return "dependency"
        if any(k in err for k in ["timeout", "disk", "resource", "network", "oom", "daemon_disappeared"]):
            return "resource"
        if any(k in root for k in ["agent_offline", "channel_terminated", "dns_failure", "no_space_left"]):
            return "resource"
        if any(k in err for k in ["build", "compile", "xcode", "kotlin", "archive", "lint"]):
            return "build_artifact"
        if "merge" in stage:
            return "merge_conflict"
        if "sign" in stage:
            return "signing"
        return "build_artifact"

    @staticmethod
    def gt_main_category_semantic(row: dict[str, Any]) -> str:
        """Text-semantics ağırlıklı GT: özellikle anonim kullanıcı loglarında daha adil."""
        md = row.get("metadata", {})
        err = str(md.get("error_type", "")).lower()
        stage = str(md.get("failed_stage", "")).lower()
        root = str(row.get("root_cause", "")).lower()
        text = "\n".join([
            str(row.get("log_chunk", "")),
            str(row.get("error_message", "")),
            str(row.get("ground_truth_rca", "")),
            root,
            err,
            stage,
        ]).lower()

        if any(k in text for k in ["merge conflict", "conflict (", "automatic merge failed", "<<<<<<<"]):
            return "merge_conflict"
        if any(k in text for k in ["codesign", "provisioning profile", "keystore", "cfbundleversion", "exportarchive"]):
            return "signing"
        if any(k in text for k in ["unauthorized", "forbidden", "permission denied", "invalid token", "expired token", "authentication failed", "access denied"]):
            return "authentication"
        if any(k in text for k in ["could not resolve package dependencies", "could not resolve host", "podfile", "package.resolved", "swift package manager", "spm", "cocoapods", "dependency resolution"]):
            return "dependency"
        if any(k in text for k in ["daemon disappeared", "kotlin daemon", "outofmemory", "no space left", "agent offline", "requestabortedexception", "timed out", "exit code 143", "aborted by"]):
            return "resource"

        # Legacy kurala geri düş.
        return Evaluator.gt_main_category_legacy(row)

    @staticmethod
    def gt_main_category_label(row: dict[str, Any]) -> str:
        """Hand-verified ground truth; see docs/labeling_guideline.md."""
        category = row.get("main_category")
        if not category:
            raise ValueError(f"record {row.get('id', '<no id>')!r} has no main_category")
        return category

    @staticmethod
    def gt_main_category(row: dict[str, Any], mode: str = "label") -> str:
        if mode == "label":
            return Evaluator.gt_main_category_label(row)
        if mode == "semantic":
            return Evaluator.gt_main_category_semantic(row)
        return Evaluator.gt_main_category_legacy(row)

    @staticmethod
    def to_cilog(row: dict[str, Any], run_id: int | str) -> CiLog:
        md = row.get("metadata", {})
        return CiLog(
            platform=md.get("platform", row.get("platform", "shared")),
            pipeline_name=md.get("job", "eval-job"),
            run_id=str(run_id),
            status=str(md.get("status", "FAILURE")).lower(),
            raw_log=row.get("log_chunk") or row.get("error_message") or "",
            branch="eval/branch",
            commit_sha="eval-sha",
            target_branch="develop",
            pr_id="",
        )

    def run(self, cfg: EvalConfig, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if cfg.log_source not in LOG_SOURCES:
            raise ValueError(f"unknown log source {cfg.log_source!r}")
        # Checked for every record before anything is called.
        full_logs = self.load_full_logs(rows) if cfg.log_source == "full" else None

        os.environ["ENABLE_PENDING_STORE"] = "0"
        os.environ["ENABLE_RAG_ROUTING"] = "1" if cfg.rag_enabled else "0"
        os.environ["OLLAMA_RCA_MODEL"] = cfg.model

        client = None
        if cfg.backend == "openrouter":
            from .openrouter import OpenRouterClient
            client = OpenRouterClient(cfg.model, cfg.provider)

        analyzer_cls = RAGAllAnalyzer if cfg.rag_all else EvalAnalyzer
        analyzer: EvalAnalyzer = analyzer_cls(
            rca_model=cfg.model, think=cfg.think, client=client, router=cfg.router)
        routed = cfg.rag_enabled and not cfg.rag_all

        latencies: list[float] = []
        correct = 0
        parse_fallbacks = 0
        fallback_ids: list[str] = []
        hard_errors = 0
        per_row: list[dict[str, Any]] = []

        corpus = Evaluator(str(INDEXED_DATASET)).load_rows(0) if cfg.loo else []

        for i, row in enumerate(rows, start=1):
            log = self.to_cilog(row, i)
            if full_logs is not None:
                log.raw_log = full_logs[i - 1]
            gt = self.gt_main_category(row, cfg.gt_mode)
            analyzer.reset_metrics()
            excluded = ids_to_exclude(row, corpus) if cfg.loo else []
            t0 = time.perf_counter()
            try:
                if routed and cfg.router == "oracle":
                    analyzer.oracle_category = self.gt_main_category_label(row)
                with exclude_source_ids(excluded):
                    out = analyzer.analyze(log)
                dt = time.perf_counter() - t0
                if analyzer.llm_error is not None:
                    raise analyzer.llm_error
                latencies.append(dt)
                ok = out.main_category == gt
                if ok:
                    correct += 1
                fallback = analyzer.fell_back or out.explanation.lower().startswith("pattern-based classification")
                if fallback:
                    parse_fallbacks += 1
                    fallback_ids.append(str(row.get("id", f"row-{i}")))
                per_row.append({
                    "id": str(row.get("id", f"row-{i}")),
                    "platform": row.get("metadata", {}).get("platform", row.get("platform", "")),
                    "error_type": row.get("metadata", {}).get("error_type", ""),
                    "gt": gt,
                    "pred": out.main_category,
                    "ok": ok,
                    "confidence": round(float(getattr(out, "confidence", 0.0) or 0.0), 3),
                    "latency_sec": round(dt, 3),
                    **self._measurements(analyzer.metrics, dt),
                    **analyzer.routing,
                    **analyzer.model_text,
                    **analyzer.retrieval_trace,
                    **analyzer.model_io,
                    "raw_log_chars": len(log.raw_log),
                    "parse_fallback": fallback,
                    "excluded_ids": excluded,
                })
            except Exception as e:
                hard_errors += 1
                per_row.append({
                    "id": str(row.get("id", f"row-{i}")),
                    "gt": gt,
                    "pred": "",
                    "ok": False,
                    "error": str(e)[:200],
                    **analyzer.routing,
                    **analyzer.model_text,
                    **analyzer.retrieval_trace,
                    **analyzer.model_io,
                    "raw_log_chars": len(log.raw_log),
                })

        extra = {
            "backend": cfg.backend,
            "model": cfg.model,
            "provider_requested": cfg.provider,
            "loo": cfg.loo,
            "log_source": cfg.log_source,
            "router": cfg.router if routed else None,
            "num_predict": int(os.getenv("OLLAMA_NUM_PREDICT", "180")),
            "reasoning_rows": sum(bool(r.get("reasoning_returned")) for r in per_row),
        }
        for key in ("retrieval_sec", "llm_sec", "total_sec", "prompt_tokens", "completion_tokens"):
            values = [r[key] for r in per_row if r.get(key) is not None]
            extra[f"{key}_median"] = round(statistics.median(values), 3) if values else None

        n = len(latencies)
        if n == 0:
            return {
                "config": cfg.name,
                "n_ok": 0,
                "n_total": len(rows),
                "hard_errors": hard_errors,
                "parse_fallbacks": parse_fallbacks,
                "fallback_ids_count": len(fallback_ids),
                "fallback_ids": fallback_ids,
                "gt_mode": cfg.gt_mode,
                "main_category_acc": 0.0,
                "latency_median_sec": None,
                "latency_p95_sec": None,
                **extra,
                "per_row": per_row,
            }

        ordered = sorted(latencies)
        p95_idx = max(0, math.ceil(0.95 * n) - 1)
        return {
            "config": cfg.name,
            "n_ok": n,
            "n_total": len(rows),
            "hard_errors": hard_errors,
            "parse_fallbacks": parse_fallbacks,
            "fallback_ids_count": len(fallback_ids),
            "fallback_ids": fallback_ids,
            "gt_mode": cfg.gt_mode,
            "main_category_acc": round(correct / n, 4),
            "latency_median_sec": round(statistics.median(ordered), 3),
            "latency_p95_sec": round(ordered[p95_idx], 3),
            **extra,
            "per_row": per_row,
        }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AgentOps evaluation runner")
    p.add_argument("--dataset", default="agentops/data/dataset.jsonl")
    p.add_argument("--limit", type=int, default=5, help="0 means full dataset")
    p.add_argument("--model", default="llama3.1:8b")
    p.add_argument("--name", default="RAG-Routing (8B, ours)")
    p.add_argument("--rag", choices=["on", "off", "all"], default="on")
    p.add_argument("--router", choices=["knn", "keyword", "oracle"], default="knn",
                   help="how --rag on guesses the category; oracle uses the true label (evaluation only)")
    p.add_argument("--log-source", choices=LOG_SOURCES, default="excerpt",
                   help="excerpt analyzes log_chunk; full analyzes the file named in each record's "
                        "full_log field, relative to the dataset file")
    p.add_argument("--think", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--gt-mode", choices=["label", "legacy", "semantic"], default="label")
    p.add_argument("--out", default="", help="optional json output path")
    p.add_argument("--no-loo", action="store_true",
                   help="allow retrieval to return the record being analyzed (leave-one-out is on by default)")
    p.add_argument("--backend", choices=["ollama", "openrouter"], default="ollama")
    p.add_argument("--provider", default="",
                   help="openrouter only: pin requests to this provider slug, without fallbacks")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    think_val: bool | None
    if args.think == "auto":
        think_val = None
    elif args.think == "on":
        think_val = True
    else:
        think_val = False

    cfg = EvalConfig(
        name=args.name,
        model=args.model,
        rag_enabled=(args.rag in {"on", "all"}),
        rag_all=(args.rag == "all"),
        think=think_val,
        gt_mode=args.gt_mode,
        loo=not args.no_loo,
        backend=args.backend,
        provider=args.provider,
        router=args.router,
        log_source=args.log_source,
    )
    evaluator = Evaluator(args.dataset)
    rows = evaluator.load_rows(args.limit)
    try:
        result = evaluator.run(cfg, rows)
    except FullLogError as e:
        raise SystemExit(f"Error: {e}")
    text = json.dumps(result, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
