"""Pluggable LLM client.

Default backend: Ollama (local). Stub backend: deterministic canned responses
so the agent loop can be exercised without an LLM server (useful for CI / first
run before Ollama is installed). Backend is chosen by the DSCRIBE_LLM env var.

The shape of the call is deliberately small:
    client.chat(messages, response_format="json")
Returns a string the agent will parse as JSON. We do NOT use a vendor-specific
tool-call API — tools are dispatched by the agent loop based on JSON the LLM
emits. This keeps the loop transparent and identical across backends.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Optional

import requests


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


class LLMError(Exception):
    pass


class LLMClient:
    def chat(self, messages: list[Message], response_format: str = "text") -> str:
        raise NotImplementedError


# ---- Ollama backend --------------------------------------------------------

class OllamaClient(LLMClient):
    def __init__(self, model: str = "llama3.1", host: str = "http://localhost:11434",
                 temperature: float = 0.0, timeout: float = 120.0):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages: list[Message], response_format: str = "text") -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if response_format == "json":
            payload["format"] = "json"

        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
                r.raise_for_status()
                data = r.json()
                return data["message"]["content"]
            except (requests.RequestException, KeyError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(0.5 * (2 ** attempt))
        raise LLMError(f"Ollama call failed after retries: {last_err}")


# ---- Stub backend ----------------------------------------------------------

class StubClient(LLMClient):
    """Returns canned JSON actions that follow a sensible plan.

    Lets the agent loop be tested end-to-end without an LLM. Plays a fixed
    script: search for each section, record what it finds, then finalize.
    """

    def __init__(self):
        self.calls = 0
        # Hard-coded action sequence. Replayed verbatim — the loop will still
        # log, dispatch tools, and validate fabrication guarantees.
        self._script = [
            {"reasoning": "Need patient demographics first.",
             "action": "search_documents", "args": {"query": "patient name age sex MRN"}},
            {"reasoning": "Check admission/discharge dates.",
             "action": "search_documents", "args": {"query": "admission date discharge date"}},
            {"reasoning": "Find diagnoses.",
             "action": "search_documents", "args": {"query": "diagnosis"}},
            {"reasoning": "No more useful info without LLM; finalize with what we have.",
             "action": "finalize", "args": {}},
        ]

    def chat(self, messages: list[Message], response_format: str = "text") -> str:
        idx = min(self.calls, len(self._script) - 1)
        self.calls += 1
        return json.dumps(self._script[idx])


# ---- Factory ---------------------------------------------------------------

def make_client() -> LLMClient:
    backend = os.environ.get("DSCRIBE_LLM", "ollama").lower()
    if backend == "stub":
        return StubClient()
    if backend == "ollama":
        model = os.environ.get("DSCRIBE_OLLAMA_MODEL", "qwen2.5:7b")
        host = os.environ.get("DSCRIBE_OLLAMA_HOST", "http://localhost:11434")
        # Pre-flight: confirm the model is actually available so we don't 404
        # the agent loop on its very first call.
        try:
            r = requests.get(f"{host.rstrip('/')}/api/tags", timeout=5)
            r.raise_for_status()
            installed = {m["name"] for m in r.json().get("models", [])}
            if model not in installed:
                raise LLMError(
                    f"Ollama model {model!r} is not pulled (have: {sorted(installed)}). "
                    f"Run: `ollama pull {model}` or set DSCRIBE_OLLAMA_MODEL to one you have."
                )
        except requests.RequestException as e:
            raise LLMError(
                f"Cannot reach Ollama at {host}: {e}. Is `ollama serve` running?"
            )
        return OllamaClient(
            model=model, host=host,
            temperature=float(os.environ.get("DSCRIBE_TEMPERATURE", "0.0")),
        )
    raise ValueError(f"Unknown DSCRIBE_LLM={backend}")
