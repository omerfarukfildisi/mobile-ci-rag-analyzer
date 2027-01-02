# Mobile CI/CD RAG Analyzer

> RAG-augmented root cause analysis for iOS & Android mobile CI/CD pipelines.

Mobile CI/CD pipelines fail in recurring, predictable patterns. This system automatically intercepts Jenkins build failures, retrieves semantically similar historical fixes from a Qdrant vector database, and generates structured root cause analysis using a locally-run LLM — on-premise by default, no cloud API required (only the optional evaluation backend `openrouter` calls one).

---

## How It Works

```
Jenkins build failure
         │
         ▼
  ┌─────────────┐
  │  Log Parser │  ← extracts error type, platform, stage
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │ RAG Router  │  ← selects relevant knowledge collections
  └──────┬──────┘
         │
    ┌────┴──────────────────────────────┐
    │                                   │
    ▼                                   ▼
Historical Fixes                 Platform Knowledge
Dependency RAG                   Conflict Resolution
    │                                   │
    └──────────────┬────────────────────┘
                   │  retrieved context
                   ▼
          ┌─────────────────┐
          │   Ollama LLM    │  ← llama3.1:8b, runs locally
          └────────┬────────┘
                   │
                   ▼
       ┌───────────────────────┐
       │  Structured RCA       │
       │  • main_category      │
       │  • root_cause         │
       │  • explanation        │
       │  • fix suggestion     │
       │  • confidence score   │
       └───────────┬───────────┘
                   │
                   ▼
          n8n Webhook
          ├── Slack notification
          └── Bitbucket PR comment
```

---

## Prompt

The LLM gets these sections, in this order:

| Section | Content | When |
|---|---|---|
| `CI LOG` | platform, pipeline, branch, commit and the failure excerpt of the log | always |
| `SIMILAR PAST FAILURES` | category counts of the 5 most similar `historical_fixes` records (no category or platform filter) | retrieval is on and there is at least one neighbor |
| `RAG CONTEXT` | retrieved examples | retrieval is on and something was found |
| `TASK` | category definitions and the JSON to return | always |

The excerpt is the text around lines that look like errors, at most the last 3500 characters. In a GitHub Actions log (one with a line starting with `##[error]`) only the failed step is searched: from the end of its `##[group]Run` header to its last `##[error]` line, with lines cut to 300 characters. Later steps and the post-job cleanup are left out.

The similar-failures section looks like this, most frequent category first, ties to the most similar record:

```
=== SIMILAR PAST FAILURES ===
Categories of the 5 most similar past failures: resource x4, build_artifact x1
These may not match the current failure; the log takes precedence.
```

The kNN router votes on the result of that same search; the `oracle` and `keyword` routers change only which modules are queried.

A past failure appears in `RAG CONTEXT` as follows, the same way in routing and in RAG-All. `Log` is the last 300 characters of the stored log, and the `Fix` line is left out when the record has no fix:

```
[historical] Category: <category>
Log: <end of the failure log>
Notes: <what is known about the failure>
Fix: <what was done to fix it>
```

Routing takes 3 historical examples and 1 example from each other module, from at most 2 modules; RAG-All takes 5 from each of the 4 modules. When the context is over its character limit, whole examples are dropped from the end.

---

## Features

- **4 specialized RAG collections** — each tuned for a different failure class
- **Semantic routing** — error type detection picks the right knowledge base before querying
- **100-entry anonymized dataset** — real iOS/Android CI failure patterns with ground truth RCA
- **Fully local** — Qdrant + Ollama, no data leaves your infrastructure (unless you evaluate with `--backend openrouter`)
- **Feedback loop** — low-confidence results go to a pending queue; human-approved fixes are promoted back into the vector store
- **Jenkins-native** — single `post { failure { ... } }` block integration
- **n8n automation** — routes results to Slack channels and Bitbucket PR comments

---

## Architecture

| Layer | Component | Technology |
|---|---|---|
| Vector Store | 4 Qdrant collections | [Qdrant](https://qdrant.tech) |
| Embeddings | `nomic-embed-text` | [Ollama](https://ollama.com) |
| LLM | `llama3.1:8b` | [Ollama](https://ollama.com) |
| Orchestration | Python 3.11+ | — |
| Workflow | Webhook → Slack / Bitbucket | [n8n](https://n8n.io) |
| CI System | Jenkins Pipelines | Jenkinsfile |

---

## RAG Collections

| Collection | What it stores | Triggered by |
|---|---|---|
| `historical_fixes` | Past failure → fix pairs from real CI logs | All failure types |
| `dependency_knowledge` | CocoaPods, SPM, Gradle dependency patterns | `dependency_error`, `spm_*`, `cocoapods_*` |
| `platform_knowledge` | Xcode, Gradle, Fastlane platform errors | `xcode_build_error`, `gradle_*`, `export_failed` |
| `conflict_resolution` | Git merge conflict patterns for mobile files | `merge_conflict`, `git_merge_conflict` |

---

## Dataset

`agentops/data/dataset.jsonl` contains **100 anonymized CI failure records** collected from real iOS and Android mobile pipelines.

### Coverage

| Platform | Failure Category | Examples |
|---|---|---|
| iOS | Resource / Network | Git clone timeout, SPM DNS failure, agent disconnect |
| iOS | Build Artifact | Xcode build error, SwiftFormat failure, archive failed |
| iOS | Dependency | CocoaPods conflict, SPM resolution failure |
| iOS | Signing | Distribution cert missing, provisioning profile error |
| iOS | Merge Conflict | `.pbxproj` conflict, `Podfile.lock` conflict |
| Android | Build Artifact | Gradle daemon crash, Kotlin compile error, KAPT error |
| Android | Resource / Network | Gradle cache lock, JVM crash, curl timeout |
| Android | Merge Conflict | `build.gradle` conflict, `AndroidManifest.xml` conflict |
| Android | Dependency | Unresolved reference, missing interface implementation |

### Record Schema

```json
{
  "id": "example-ios-001",
  "metadata": {
    "platform": "ios",
    "error_type": "spm_dns_resolution_failure",
    "failed_stage": "Xcode Build",
    "status": "FAILURE"
  },
  "log_chunk": "...",
  "error_message": "...",
  "ground_truth_rca": "...",
  "fix": { "type": "...", "description": "...", "code": "..." },
  "rag_query": "..."
}
```

### Ground truth labels

Each record has a `main_category` field whose value was verified by hand, following [docs/labeling_guideline.md](docs/labeling_guideline.md). The evaluation runner uses it as ground truth by default (`--gt-mode label`); the heuristic modes remain available as `--gt-mode legacy` and `--gt-mode semantic`.

The labels are kept in `agentops/data/main_category_labels.csv`. After editing that file, run `python3 tools/apply_labels.py` to update the dataset. `python3 tools/compare_labels.py` shows where the legacy heuristic disagrees with the labels.

---

## Quick Start

### 1. Prerequisites

```bash
# Qdrant — local vector database
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant

# Ollama — local LLM runtime
brew install ollama
ollama serve

# Pull required models
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

### 2. Install

```bash
git clone https://github.com/omerfarukfildisi/mobile-ci-rag-analyzer.git
cd mobile-ci-rag-analyzer

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 3. Configure

```bash
cp .env.example .env
```

```env
# Qdrant
QDRANT_URL=http://localhost:6333

# Ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b

# n8n (optional)
N8N_WEBHOOK_URL=http://localhost:5678/webhook/agentops

# RAG tuning
RAG_MIN_SCORE=0.60
```

### 4. Seed the vector database

```bash
python tools/seed_collections.py
```

This drops and rebuilds the four RAG collections from `agentops/data/dataset.jsonl` only; other files such as `fault_injection.jsonl` are never indexed. Every point built from a record carries its id (`source_ids`) so that the evaluation can leave it out; the hand-written default dependency patterns have none. `python -m agentops.cli db-status` shows the collection sizes.

### 5. Run demo analyses

```bash
# .pbxproj merge conflict
python -m agentops.cli demo pbxproj_conflict

# SPM DNS resolution failure
python -m agentops.cli demo spm_dns_exit74

# CocoaPods version conflict
python -m agentops.cli demo cocoapods_error

# iOS signing error
python -m agentops.cli demo signing_error
```

---

## Jenkins Integration

Add to your `Jenkinsfile`:

```groovy
pipeline {
    agent any
    stages {
        // ... your existing stages
    }
    post {
        failure {
            sh """
                source /path/to/.venv/bin/activate
                python -m agentops.cli analyze \
                  --run-id "${BUILD_TAG}" \
                  --platform "${PLATFORM}" \
                  --app "${APP_NAME}" \
                  --environment "${ENVIRONMENT}" \
                  --reason "Stage failed: ${STAGE_NAME}" \
                  --log-file /tmp/agentops_raw_log.txt
            """
        }
    }
}
```

The analyzer will:
1. Parse the failure log
2. Route to the relevant RAG collection
3. Retrieve top-k similar historical fixes
4. Generate structured RCA with the LLM
5. Post results to Slack and comment on the Bitbucket PR

---

## CLI Reference

```bash
# Analyze a real failure log
python -m agentops.cli analyze \
  --run-id jenkins-my-app-PR-42-123 \
  --platform iOS \
  --app MyApp \
  --environment staging \
  --reason "Stage failed: Xcode Build" \
  --log-file /path/to/build.log

# Run a demo with a built-in sample log
python -m agentops.cli demo [log_key]

# Check Qdrant collection sizes
python -m agentops.cli db-status

# List low-confidence pending analyses
python -m agentops.cli pending

# Promote a pending analysis to historical_fixes
python -m agentops.cli promote <run_id> --pr-title "Fix: SPM DNS timeout"
```

---

## Evaluation

Evaluation results comparing model versions (8B / 9B) and RAG modes (no RAG / RAG routing / RAG all) are written to the path given with `--out`. The `eval_results/` folder is not part of the repository; create it yourself before running, as the first command below does.

```bash
# Run evaluation against the full dataset (requires Ollama and Qdrant, see Quick Start)
mkdir -p eval_results
python -m agentops.evaluation_runner \
  --dataset agentops/data/dataset.jsonl \
  --limit 0 \
  --model llama3.1:8b \
  --rag on \
  --gt-mode label \
  --out eval_results/my_run.json
```

`--rag` takes `on` (routing), `off` (no retrieval) or `all`. `--limit` defaults to 5 records; `0` runs the whole dataset.

`--rag off` does no retrieval at all. In the other modes, a Qdrant, embedding or module error makes the record a hard error and the LLM is not called; finding nothing is not an error. The CLI and the service instead print a warning and continue without that part; when the query cannot be embedded, they skip retrieval as a whole.

A record that cannot be embedded is never written to the four RAG collections: indexing raises an error, and a batch is written completely or not at all. If this happens while promoting a pending analysis, the pending record is kept; `/feedback` answers 503 and can be called again.

### Full logs

`--log-source excerpt` (default) analyzes each record's `log_chunk`. `--log-source full` reads the complete log from the file named in the record's `full_log` field, relative to the folder of the dataset file:

```json
{ "id": "example-001", "full_log": "logs/example-001.txt", "log_chunk": "...", "main_category": "..." }
```

If any selected record has no `full_log`, or its file is missing or empty, the run stops before any model call and lists those records. Leave-one-out keeps comparing `log_chunk`.

### Leave-one-out

By default, retrieval never returns points built from the record being analyzed, or from records with an identical `log_chunk`. `--no-loo` turns this off.

### OpenRouter backend

`--backend openrouter` sends the prompt to OpenRouter instead of the local LLM. **The CI log excerpt and retrieved context then leave your machine.** Ollama is still needed for embeddings.

```bash
OLLAMA_NUM_PREDICT=600 python -m agentops.evaluation_runner \
  --backend openrouter \
  --model meta-llama/llama-3.1-8b-instruct \
  --provider coreweave/bf16 \
  --rag on --limit 0 \
  --out eval_results/my_run.json
```

The key is read from `OPENROUTER_API_KEY` (or the `export` line in `~/.zshrc`). `--provider` pins one provider without fallbacks. Models and providers used are listed in [docs/eval_models.md](docs/eval_models.md).

Each result row records `retrieval_sec`, `llm_sec`, `total_sec`, `prompt_tokens` and `completion_tokens`; the summary has their medians, and `log_source`.

Each row also records what the model wrote and what it was given:

- `failure_chunk`: the part of the log that goes into the prompt; `raw_log_chars`: length of the log it was taken from.
- `raw_response`: the model's whole reply, also when it is not valid JSON; empty when there was none.
- `root_cause`, `explanation`, `suggestion`: the model's own text, untruncated; empty when its reply could not be parsed.
- `hint_neighbors`: record id, category and score of the neighbors behind `SIMILAR PAST FAILURES`.
- `rag_sources`: module, `source_ids` and score of every example that reached the prompt. Hand-written dependency patterns have no `source_ids`.
- `rag_dropped`: examples left out because of the context limit.

### Evaluated configurations

| Mode | Flag | Description |
|---|---|---|
| `no_rag` | `--rag off` | LLM only, no retrieval |
| `rag_routing` | `--rag on` | Semantic routing → targeted collection query |
| `rag_all` | `--rag all` | Query all 4 collections, merge results |

---

## Project Structure

```
mobile-ci-rag-analyzer/
├── agentops/
│   ├── __init__.py
│   ├── analyzer.py            # SimpleAnalyzer + OllamaAnalyzer
│   ├── cli.py                 # CLI entrypoint
│   ├── evaluation_runner.py   # Batch evaluation
│   ├── feedback_service.py    # Pending queue + promote logic
│   ├── github_log.py          # Failed step of a GitHub Actions log
│   ├── log_models.py          # CiLog, AnalysisResult models
│   ├── notifier.py            # Console + n8n webhook notifier
│   ├── ontology.py            # Error taxonomy definitions
│   ├── retrieval.py           # Example format, context limit, retrieval errors
│   ├── data/
│   │   └── dataset.jsonl      # 100-entry anonymized dataset
│   ├── knowledge/
│   │   ├── error_knowledge.py
│   │   └── error_ontology.json
│   └── rag/
│       ├── qdrant_client.py       # Qdrant connection (env-based)
│       ├── router.py              # RAG module selector
│       ├── embedder.py            # nomic-embed-text via Ollama
│       ├── historical_fix.py      # Historical fix RAG
│       ├── dependency.py          # Dependency error RAG
│       ├── platform_knowledge.py  # Platform-specific RAG
│       ├── conflict_resolution.py # Merge conflict RAG
│       └── pending_store.py       # Low-confidence queue
├── n8n_workflow.json          # n8n workflow export
├── requirements.txt
├── setup.py
└── .env.example
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server address |
| `QDRANT_API_KEY` | _(empty)_ | API key for Qdrant Cloud (optional) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_MODEL` | `llama3.1:8b` | LLM model for analysis |
| `N8N_WEBHOOK_URL` | _(empty)_ | n8n webhook endpoint |
| `BITBUCKET_HOST` | _(empty)_ | Bitbucket server host |
| `BITBUCKET_PR_WORKSPACE` | _(empty)_ | Bitbucket workspace slug |
| `BITBUCKET_PR_REPO` | _(empty)_ | Bitbucket repo slug |
| `RAG_MIN_SCORE` | `0.60` | Minimum cosine similarity threshold |
| `RAG_HISTORICAL_TOP_K` | `3` | Routing: examples from `historical_fixes` |
| `RAG_TOP_K` | `1` | Routing: examples from each other module |
| `RAG_MAX_MODULES` | `2` | Routing: modules queried per category |
| `RAG_ALL_TOP_K` | `5` | RAG-All: examples from each module |
| `RAG_CONTEXT_MAX_CHARS` | `8000` | Routing: context limit in characters |
| `RAG_ALL_CONTEXT_MAX_CHARS` | `24000` | RAG-All: context limit in characters |

---

## License

MIT
