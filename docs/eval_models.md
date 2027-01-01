# Evaluation models (OpenRouter backend)

Slugs, providers and quantization as listed by OpenRouter's `models/{slug}/endpoints` API on 2027-01-01.

| Model slug | `--provider` | Provider | Quantization |
|---|---|---|---|
| `meta-llama/llama-3.1-8b-instruct` | `coreweave/bf16` | CoreWeave | bf16 |
| `meta-llama/llama-4-maverick` | `parasail/fp8` | Parasail | fp8 |
| `qwen/qwen3.5-9b` | `parasail/bf16` | Parasail | bf16 |
| `qwen/qwen3.5-35b-a3b` | `parasail/fp8` | Parasail | fp8 |
| `qwen/qwen4-35b-a3b` | `coreweave/bf16` | CoreWeave | bf16 |

All five endpoints accept `response_format`. `llama-4-maverick` had a single endpoint (Parasail).

Request settings, identical for all models and all `--rag` modes:

- `temperature` 0.1 (`OLLAMA_TEMPERATURE`)
- `max_tokens` 600: run with `OLLAMA_NUM_PREDICT=600`. The code default (180) truncates the JSON of the Qwen models.
- `response_format: {"type": "json_object"}`
- `reasoning: {"enabled": false}`
- `provider: {"only": [<--provider>], "allow_fallbacks": false}`

Notes when comparing results:

- Latencies come from different providers and include network time.
- The Ollama backend sends `format: json` only for `--rag all` (and `think` only there); the OpenRouter backend has no such difference between modes.
