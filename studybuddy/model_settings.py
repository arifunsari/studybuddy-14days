"""Provider and model choices exposed by the existing LLM adapters."""

from __future__ import annotations

import json
import os
from urllib.error import URLError
from urllib.request import urlopen

from dotenv import load_dotenv

load_dotenv()

PROVIDERS = ("OpenAI", "Ollama", "Groq", "NVIDIA")
PROVIDER_IDS = {
    "OpenAI": "openai",
    "Ollama": "ollama",
    "Groq": "groq",
    "NVIDIA": "nvidia",
}
OPENAI_MODELS = (
    "gpt-6-luna",
    "gpt-6.1-terra",
    "gpt-6.2-sol",
    "gpt-6.3-astra",
)
OPENAI_MODEL_LABELS = {
    "gpt-6-luna": "GPT-6 Luna",
    "gpt-6.1-terra": "GPT-6.1 Terra",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "gpt-6.3-astra": "GPT-6.3 Astra",
}


def configured_provider() -> str:
    value = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    return next((name for name, provider in PROVIDER_IDS.items() if provider == value), "Groq")


def _unique(values: list[str | None]) -> list[str]:
    return list(dict.fromkeys(value.strip() for value in values if value and value.strip()))


def list_ollama_models() -> list[str]:
    """Return models reported as installed by the configured local Ollama server."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    try:
        with urlopen(f"{base_url}/api/tags", timeout=1.5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, TimeoutError, ValueError):
        return []
    return _unique([item.get("name") for item in payload.get("models", [])])


def models_for_provider(provider_name: str, ollama_models: list[str] | None = None) -> list[str]:
    provider = PROVIDER_IDS.get(provider_name, provider_name.lower())
    if provider == "ollama":
        return _unique(ollama_models or [])
    if provider == "openai":
        return list(OPENAI_MODELS)
    if provider == "groq":
        return _unique([
            os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b",
            os.getenv("GROQ_LARGE_MODEL"),
            os.getenv("GROQ_SMALL_MODEL"),
        ])
    if provider == "nvidia":
        return _unique([
            os.getenv("DEFAULT_MODEL"),
            os.getenv("MODEL_MEDIUM"),
        ])
    return []


def missing_provider_setting(provider_name: str) -> str | None:
    provider = PROVIDER_IDS.get(provider_name, provider_name.lower())
    key_names = {
        "openai": "OPENAI_API_KEY",
        "groq": "GROQ_API_KEY",
        "nvidia": "NVIDIA_API_KEY",
    }
    if provider in key_names and not os.getenv(key_names[provider]):
        return f"{key_names[provider]} is missing. Add it to the project .env file."
    if provider == "nvidia" and not (os.getenv("DEFAULT_MODEL") or os.getenv("MODEL_MEDIUM")):
        return "Set DEFAULT_MODEL or MODEL_MEDIUM to an NVIDIA API Catalog model."
    return None
