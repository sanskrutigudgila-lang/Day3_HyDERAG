import json
import os
import re
from pathlib import Path

import httpx

URL = "https://openrouter.ai/api/v1/chat/completions"


def _load_dotenv():
    p = Path(__file__).resolve().parent.parent / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def model_name() -> str:
    return os.environ.get("OPENROUTER_MODEL", "anthropic/claude-sonnet-5.5")


def has_key() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY"))


def chat(system: str, user: str, max_tokens: int = 2000) -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Export it or put it in .env")
    r = httpx.post(
        URL,
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model_name(),
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=120,
    )
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter error {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"]


def extract_json(text: str):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("["), text.find("{")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("No JSON in model output")
    return json.loads(text[start:])
