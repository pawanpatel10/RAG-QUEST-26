"""Unified free-tier LLM client supporting Gemini, Groq, OpenRouter, Ollama, and Extractive mode."""

from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import Any

from dotenv import dotenv_values
import httpx

from src.config import settings

# Persistent HTTP client forcing IPv4 (0.0.0.0) to avoid Windows IPv6 connect delays
_HTTP_CLIENT = httpx.Client(
    timeout=45.0,
    transport=httpx.HTTPTransport(local_address="0.0.0.0", retries=1),
)

FREE_PROVIDERS: list[dict[str, str]] = [
    {
        "id": "extractive",
        "name": "Offline Extractive (Zero API Key)",
        "cost": "100% Free & Offline",
        "default_model": "deterministic-grounded-v1",
        "notes": "No LLM API needed. Synthesizes verified excerpts & tool outputs with exact citations.",
    },
    {
        "id": "gemini",
        "name": "Google Gemini (Free Tier)",
        "cost": "Free via Google AI Studio",
        "default_model": "gemini-2.5-flash",
        "notes": "Get a free API key at https://aistudio.google.com/apikey",
    },
    {
        "id": "groq",
        "name": "Groq Cloud (Free Tier)",
        "cost": "Free Tier (Qwen 3.8 27B / GPT-OSS)",
        "default_model": "qwen/qwen3.8-27b",
        "notes": "Fast free inference. Get a key at https://console.groq.com/keys",
    },
    {
        "id": "openrouter",
        "name": "OpenRouter (:free models)",
        "cost": "Free Tier (:free suffix models)",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "notes": "Get a key at https://openrouter.ai/keys",
    },
    {
        "id": "ollama",
        "name": "Ollama (100% Local LLM)",
        "cost": "100% Free & Local",
        "default_model": "llama3.2",
        "notes": "Requires local Ollama running at http://localhost:11434",
    },
]


@dataclass
class LLMConfig:
    provider: str
    api_key: str = ""
    model: str = ""
    base_url: str = ""


def _env_val(key: str, default: str = "") -> str:
    """Read fresh .env override if present, falling back to process env/default."""
    env_path = settings.project_root / ".env"
    if env_path.exists():
        vals = dotenv_values(env_path)
        if key in vals and vals[key] is not None and str(vals[key]).strip() != "":
            return str(vals[key]).strip()
    return (os.getenv(key) or default).strip()


def resolve_llm_config(
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> LLMConfig:
    """Resolve effective LLM configuration from request overrides or .env/environment."""
    prov = (provider or _env_val("LLM_PROVIDER", settings.llm_provider) or "extractive").strip().lower()
    if prov == "gemini":
        return LLMConfig(
            provider="gemini",
            api_key=(api_key or _env_val("GEMINI_API_KEY", settings.gemini_api_key)).strip(),
            model=(model or _env_val("GEMINI_MODEL", settings.gemini_model)).strip(),
        )
    if prov == "groq":
        return LLMConfig(
            provider="groq",
            api_key=(api_key or _env_val("GROQ_API_KEY", settings.groq_api_key)).strip(),
            model=(model or _env_val("GROQ_MODEL", settings.groq_model)).strip(),
            base_url="https://api.groq.com/openai/v1",
        )
    if prov == "openrouter":
        return LLMConfig(
            provider="openrouter",
            api_key=(api_key or _env_val("OPENROUTER_API_KEY", settings.openrouter_api_key)).strip(),
            model=(model or _env_val("OPENROUTER_MODEL", settings.openrouter_model)).strip(),
            base_url="https://openrouter.ai/api/v1",
        )
    if prov == "ollama":
        return LLMConfig(
            provider="ollama",
            model=(model or _env_val("OLLAMA_MODEL", settings.ollama_model)).strip(),
            base_url=_env_val("OLLAMA_BASE_URL", settings.ollama_base_url).rstrip("/"),
        )
    return LLMConfig(provider="extractive", model="deterministic-grounded-v1")


def call_llm(
    messages: list[dict[str, str]],
    config: LLMConfig,
    temperature: float = 0.0,
    max_tokens: int = 1200,
) -> str:
    """Call the configured free LLM provider with low-temperature deterministic settings."""
    if config.provider == "extractive":
        raise RuntimeError("Extractive mode does not invoke an external LLM.")

    if config.provider == "gemini":
        if not config.api_key:
            raise ValueError("Gemini API key is required for provider 'gemini'.")
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        contents = [
            {
                "role": "user" if m["role"] == "user" else "model",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m["role"] != "system"
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{config.model}:generateContent?key={config.api_key}"
        )
        resp = _HTTP_CLIENT.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()

    if config.provider in {"groq", "openrouter"}:
        if not config.api_key:
            raise ValueError(f"API key is required for provider '{config.provider}'.")
        headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        }
        candidate_models = [config.model]
        if config.provider == "groq":
            for alt in ("qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"):
                if alt not in candidate_models:
                    candidate_models.append(alt)

        last_resp = None
        for idx, model_name in enumerate(candidate_models):
            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max(max_tokens, 1600) if "gpt-oss" in model_name else max_tokens,
            }
            if config.provider == "groq" and "gpt-oss" in model_name:
                payload["reasoning_effort"] = "low"

            resp = _HTTP_CLIENT.post(f"{config.base_url}/chat/completions", headers=headers, json=payload)
            last_resp = resp
            if resp.status_code == 200:
                data = resp.json()
                return (data["choices"][0]["message"].get("content") or "").strip()
            if resp.status_code in {404, 429} and idx < len(candidate_models) - 1:
                if resp.status_code == 429:
                    retry_after = resp.headers.get("retry-after")
                    delay = min(float(retry_after), 2.5) if retry_after and retry_after.replace(".", "", 1).isdigit() else 1.0
                    time.sleep(delay)
                continue
            resp.raise_for_status()

        assert last_resp is not None
        last_resp.raise_for_status()

    if config.provider == "ollama":
        payload = {
            "model": config.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        resp = _HTTP_CLIENT.post(f"{config.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"].strip()

    raise ValueError(f"Unsupported LLM provider: {config.provider}")


def check_ollama_available() -> bool:
    """Quickly probe if local Ollama server is running."""
    try:
        url = settings.ollama_base_url.replace("://localhost", "://127.0.0.1")
        with httpx.Client(timeout=0.5) as client:
            resp = client.get(f"{url}/api/tags")
            return resp.status_code == 200
    except Exception:
        return False
