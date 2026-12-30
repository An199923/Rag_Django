import re
import time

import httpx
from django.conf import settings

RETRY_STATUS = {429, 500, 502, 503, 504}


def chat(messages: list[dict], max_tokens: int | None = None, temperature: float | None = None):
    """One non-streaming call to an OpenAI-compatible API (Gemini or vLLM).
    Retries rate limits/transient errors; the timing returned is for the successful attempt only."""
    headers = {"Content-Type": "application/json"}
    if settings.LLM_API_KEY:
        headers["Authorization"] = f"Bearer {settings.LLM_API_KEY}"
    body = {
        "model": settings.LLM_MODEL,
        "messages": messages,
        "temperature": settings.TEMPERATURE if temperature is None else temperature,
        "max_tokens": max_tokens or settings.MAX_OUTPUT_TOKENS,
        "stream": False,
    }
    if settings.SEND_SEED:
        body["seed"] = settings.SEED
    if settings.LLM_REASONING_EFFORT:
        body["reasoning_effort"] = settings.LLM_REASONING_EFFORT

    last = None
    for attempt in range(settings.LLM_MAX_RETRIES):
        t0 = time.perf_counter()
        try:
            r = httpx.post(f"{settings.LLM_BASE_URL}/chat/completions", json=body, headers=headers, timeout=300)
            if r.status_code in RETRY_STATUS:
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                time.sleep(min(2 ** attempt * 2, 60))
                continue
            r.raise_for_status()
        except httpx.TransportError as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt * 2, 60))
            continue
        ms = (time.perf_counter() - t0) * 1000
        data = r.json()
        text = data["choices"][0]["message"].get("content") or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        return text, data.get("usage", {}), ms
    raise RuntimeError(f"LLM call failed after {settings.LLM_MAX_RETRIES} attempts: {last}")
