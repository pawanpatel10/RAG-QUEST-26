"""Unified free-tier LLM client supporting Gemini, Groq, OpenRouter, Ollama, and Extractive mode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from src.config import settings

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
        "cost": "Free Tier (Llama 3.3 70B)",
        "default_model": "llama-3.3-70b-versatile",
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


def resolve_llm_config(
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> LLMConfig:
    """Resolve effective LLM configuration from request overrides or environment."""
    prov = (provider or settings.llm_provider or "extractive").strip().lower()
    if prov == "gemini":
        return LLMConfig(
            provider="gemini",
            api_key=(api_key or settings.gemini_api_key).strip(),
            model=(model or settings.gemini_model).strip(),
        )
    if prov == "groq":
        return LLMConfig(
            provider="groq",
            api_key=(api_key or settings.groq_api_key).strip(),
            model=(model or settings.groq_model).strip(),
            base_url="https://api.groq.com/openai/v1",
        )
    if prov == "openrouter":
        return LLMConfig(
            provider="openrouter",
            api_key=(api_key or settings.openrouter_api_key).strip(),
            model=(model or settings.openrouter_model).strip(),
            base_url="https://openrouter.ai/api/v1",
        )
    if prov == "ollama":
        return LLMConfig(
            provider="ollama",
            model=(model or settings.ollama_model).strip(),
            base_url=settings.ollama_base_url,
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
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(url, json=payload)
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
        payload = {
            "model": config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(f"{config.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    if config.provider == "ollama":
        payload = {
            "model": config.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{config.base_url}/api/chat", json=payload)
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
