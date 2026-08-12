"""
Gemini LLM wrapper for QAKGR.

Used for answer realization, baseline answer generation, and optional
LLM-as-judge evaluation. The model is configured in ``pipeline/config.py``.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

import config

try:
    from google import genai
    from google.genai import types as genai_types

    _CLIENT = genai.Client(api_key=config.GEMINI_API_KEY)
    _NEW_SDK = True
except Exception:
    import google.generativeai as _old_genai

    _old_genai.configure(api_key=config.GEMINI_API_KEY)
    _CLIENT = None
    _NEW_SDK = False


PROVIDER = "gemini"
MODEL = config.GEMINI_MODEL
_LAST_BATCH_ERRORS: dict[int, str] = {}

# Cumulative time spent sleeping on retry backoff during the most recent
# generate() call. Callers that time end-to-end latency around generate()
# should subtract this so rate-limit backoff (e.g. 60s on HTTP 429) is not
# counted as retrieval/generation cost. Reset at the start of every call.
_LAST_SLEEP_MS: float = 0.0


def get_last_sleep_ms() -> float:
    """Retry-backoff sleep time (ms) incurred by the most recent generate() call."""
    return _LAST_SLEEP_MS


def _extract_json(text: str) -> Any:
    """Parse JSON, tolerating fenced Markdown or brief prose around JSON."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("empty response")

    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.S | re.I)
    if fenced:
        raw = fenced.group(1).strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start_candidates = [idx for idx in (raw.find("{"), raw.find("[")) if idx >= 0]
        if not start_candidates:
            raise
        start = min(start_candidates)
        end = max(raw.rfind("}"), raw.rfind("]"))
        if end <= start:
            raise
        return json.loads(raw[start : end + 1])


def generate(
    prompt: str,
    *,
    timeout: int | None = None,
    max_retries: int = 3,
    temperature: float = 0.0,
    model: str | None = None,
) -> str:
    """Generate a plain-text response with Gemini."""
    global _LAST_SLEEP_MS
    del timeout
    selected_model = model or MODEL
    last_error: Exception | None = None
    _LAST_SLEEP_MS = 0.0

    for attempt in range(max_retries):
        try:
            if _NEW_SDK:
                response = _CLIENT.models.generate_content(
                    model=selected_model,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(temperature=temperature),
                )
                return response.text or ""

            old_model = _old_genai.GenerativeModel(selected_model)
            response = old_model.generate_content(
                prompt,
                generation_config=_old_genai.GenerationConfig(temperature=temperature),
            )
            return response.text or ""
        except Exception as exc:
            last_error = exc
            msg = str(exc)
            wait = 60 if "429" in msg or "RESOURCE_EXHAUSTED" in msg else min(30, 2**attempt * 5)
            if attempt < max_retries - 1:
                _LAST_SLEEP_MS += wait * 1000
                time.sleep(wait)

    raise RuntimeError(f"Gemini generation failed: {last_error}")


def generate_json(
    prompt: str,
    *,
    timeout: int | None = None,
    max_retries: int = 3,
    temperature: float = 0.0,
    model: str | None = None,
) -> dict:
    """Generate and parse a JSON object with Gemini."""
    text = generate(
        prompt,
        timeout=timeout,
        max_retries=max_retries,
        temperature=temperature,
        model=model,
    )
    parsed = _extract_json(text)
    if not isinstance(parsed, dict):
        raise ValueError("Gemini response JSON is not an object")
    return parsed


def generate_batch(
    items: list[dict],
    system_prompt: str,
    *,
    batch_size: int = 20,
    timeout: int | None = None,
    max_retries: int = 3,
) -> list[str]:
    """Generate answers for QA items."""
    del batch_size
    global _LAST_BATCH_ERRORS
    _LAST_BATCH_ERRORS = {}
    answers: list[str] = []

    for idx, item in enumerate(items):
        question = item.get("question", "")
        context = item.get("context", "")
        prompt = (
            f"{system_prompt}\n\n"
            f"PERTANYAAN:\n{question}\n\n"
            f"KONTEKS/EVIDENCE:\n{context}\n\n"
            "Jawab hanya berdasarkan konteks/evidence di atas."
        )
        try:
            answers.append(generate(prompt, timeout=timeout, max_retries=max_retries))
        except Exception as exc:
            _LAST_BATCH_ERRORS[idx] = str(exc)
            answers.append("")

    return answers


def get_last_batch_errors() -> dict[int, str]:
    return dict(_LAST_BATCH_ERRORS)
