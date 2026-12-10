"""Minimal local-LLM client (Ollama HTTP API) with schema-validated JSON output.

Every model answer is parsed and validated with Pydantic. An invalid answer is
counted and regenerated (up to ``retries``); if it is still invalid the caller
gets ``None`` and must report ``extraction_failed`` / fall back. No API key, no
data leaves the machine.
"""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
TEXT_MODEL = os.environ.get("VERICLAIM_TEXT_MODEL", "qwen2.5:7b-instruct")
VISION_MODEL = os.environ.get("VERICLAIM_VISION_MODEL", "llama3.2-vision")


@dataclass
class LLMStats:
    calls: int = 0
    regenerations: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0


def available(model: str | None = None, timeout: float = 2.0) -> bool:
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=timeout)
        if r.status_code != 200:
            return False
        if model is None:
            return True
        names = {m["name"] for m in r.json().get("models", [])}
        return model in names or f"{model}:latest" in names
    except httpx.HTTPError:
        return False


def chat_json(prompt: str, schema: type[T], *, model: str | None = None, system: str | None = None,
              images: list[Path] | None = None, retries: int = 2, stats: LLMStats | None = None,
              timeout: float = 90.0) -> T | None:
    stats = stats or LLMStats()
    model = model or TEXT_MODEL
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    user: dict = {"role": "user", "content": prompt}
    if images:
        user["images"] = [base64.b64encode(Path(p).read_bytes()).decode() for p in images]
    messages.append(user)
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=timeout, json={
                "model": model, "messages": messages, "stream": False,
                "format": schema.model_json_schema(), "options": {"temperature": 0, "num_predict": 700},
            })
            r.raise_for_status()
            body = r.json()
        except httpx.HTTPError:
            stats.calls += 1
            stats.seconds += time.perf_counter() - t0
            return None  # model unavailable: caller degrades explicitly
        stats.calls += 1
        stats.seconds += time.perf_counter() - t0
        stats.prompt_tokens += int(body.get("prompt_eval_count") or 0)
        stats.output_tokens += int(body.get("eval_count") or 0)
        content = body.get("message", {}).get("content", "")
        try:
            return schema.model_validate(json.loads(content))
        except (json.JSONDecodeError, ValidationError) as exc:
            if attempt < retries:
                stats.regenerations += 1
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content":
                                 f"Your answer was invalid ({str(exc)[:300]}). Answer again with JSON only, "
                                 f"matching the schema exactly."})
    return None
