"""OpenRouter chat completions client for the evaluation runner."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import requests

BASE_URL = "https://openrouter.ai/api/v1"
MAX_ATTEMPTS = 5


def load_api_key() -> str:
    """OPENROUTER_API_KEY from the environment, else from ~/.zshrc.

    The value must never be printed or written to a result file.
    """
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    zshrc = Path.home() / ".zshrc"
    if zshrc.exists():
        found = re.findall(
            r"""^\s*(?:export\s+)?OPENROUTER_API_KEY=["']?([^"'\s#]+)""",
            zshrc.read_text(encoding="utf-8", errors="ignore"),
            re.MULTILINE,
        )
        if found:
            return found[-1]
    raise RuntimeError("OPENROUTER_API_KEY is not set in the environment or ~/.zshrc")


class OpenRouterClient:
    def __init__(self, model: str, provider: str = "") -> None:
        self.model = model
        self.provider = provider
        self._key = load_api_key()
        self.json_mode = self._supports_json()

    def _supports_json(self) -> bool:
        """Whether the pinned provider (or any provider) accepts response_format."""
        resp = requests.get(f"{BASE_URL}/models/{self.model}/endpoints", timeout=30)
        resp.raise_for_status()
        endpoints = resp.json()["data"]["endpoints"]
        if self.provider:
            endpoints = [
                e for e in endpoints
                if self.provider in (e.get("tag"), str(e.get("tag", "")).split("/")[0])
            ]
            if not endpoints:
                raise RuntimeError(f"provider {self.provider!r} does not serve {self.model}")
        return any("response_format" in e.get("supported_parameters", []) for e in endpoints)

    def payload(self, prompt: str) -> dict[str, Any]:
        # Same temperature and token limit as the Ollama path.
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(os.getenv("OLLAMA_TEMPERATURE", "0.1")),
            "max_tokens": int(os.getenv("OLLAMA_NUM_PREDICT", "180")),
            "reasoning": {"enabled": False},
        }
        if self.json_mode and os.getenv("OLLAMA_FORCE_JSON", "1").lower() not in {"0", "false", "no"}:
            body["response_format"] = {"type": "json_object"}
        if self.provider:
            body["provider"] = {"only": [self.provider], "allow_fallbacks": False}
        return body

    def complete(self, prompt: str) -> tuple[str, dict[str, Any]]:
        """Returns (text, metadata). Retries 429/5xx, then raises."""
        body = self.payload(prompt)
        error = ""
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                time.sleep(min(2 ** attempt, 30))
            started = time.perf_counter()
            try:
                resp = requests.post(
                    f"{BASE_URL}/chat/completions",
                    headers={"Authorization": f"Bearer {self._key}"},
                    json=body,
                    timeout=300,
                )
                data = resp.json() if resp.content else {}
            except (requests.RequestException, ValueError) as e:
                error = f"request failed: {type(e).__name__}"
                continue
            # Upstream failures can also arrive as an error object with HTTP 200.
            failure = data.get("error") or next(
                (c.get("error") for c in data.get("choices", []) if c.get("error")), None)
            if resp.status_code >= 400 or failure:
                code = (failure or {}).get("code", resp.status_code)
                error = f"OpenRouter {code}: {(failure or {}).get('message', '')}"
                if code == 429 or (isinstance(code, int) and code >= 500):
                    continue
                raise RuntimeError(error)
            choice = data["choices"][0]
            message = choice.get("message", {})
            usage = data.get("usage", {})
            reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            return (message.get("content") or "").strip(), {
                "provider": data.get("provider", ""),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": reasoning_tokens,
                "reasoning_returned": bool(message.get("reasoning")) or reasoning_tokens > 0,
                "finish_reason": choice.get("finish_reason"),
                "llm_sec": time.perf_counter() - started,
                "retries": attempt,
            }
        raise RuntimeError(f"gave up after {MAX_ATTEMPTS} attempts: {error}")
