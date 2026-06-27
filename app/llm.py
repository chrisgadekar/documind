"""LLM abstraction. Default provider is Ollama (free, local, no API key).

Streams tokens so the UI can render answers as they generate. Swap to any
OpenAI-compatible endpoint (e.g. Groq's free tier) by setting LLM_PROVIDER=
openai_compatible and OPENAI_API_KEY in .env — no other code changes needed.
"""
import json
from collections.abc import Iterator

import httpx

from .config import settings


def stream_chat(system: str, user: str, stats: dict | None = None) -> Iterator[str]:
    """Stream the assistant reply token by token. If `stats` is provided it is
    populated in-place with token counts and the model name once the stream ends."""
    if settings.llm_provider == "openai_compatible":
        yield from _stream_openai(system, user, stats)
    else:
        yield from _stream_ollama(system, user, stats)


def _stream_ollama(system: str, user: str, stats: dict | None = None) -> Iterator[str]:
    payload = {
        "model": settings.ollama_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": True,
        "options": {"temperature": 0.1},
    }
    with httpx.stream(
        "POST", f"{settings.ollama_host}/api/chat", json=payload, timeout=120
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            token = data.get("message", {}).get("content", "")
            if token:
                yield token
            if data.get("done"):
                if stats is not None:
                    stats["prompt_tokens"] = data.get("prompt_eval_count")
                    stats["completion_tokens"] = data.get("eval_count")
                    stats["model"] = settings.ollama_model
                break


def _stream_openai(system: str, user: str, stats: dict | None = None) -> Iterator[str]:
    headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
    payload = {
        "model": settings.openai_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": True,
        "temperature": 0.1,
        "stream_options": {"include_usage": True},
    }
    with httpx.stream(
        "POST",
        f"{settings.openai_base_url}/chat/completions",
        json=payload,
        headers=headers,
        timeout=120,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            chunk = line[len("data: "):]
            if chunk.strip() == "[DONE]":
                break
            obj = json.loads(chunk)
            usage = obj.get("usage")
            if usage and stats is not None:
                stats["prompt_tokens"] = usage.get("prompt_tokens")
                stats["completion_tokens"] = usage.get("completion_tokens")
                stats["model"] = settings.openai_model
            choices = obj.get("choices") or [{}]
            delta = choices[0].get("delta", {}).get("content", "")
            if delta:
                yield delta
