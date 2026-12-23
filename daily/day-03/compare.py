import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

import httpx
from groq import APIError as GroqAPIError
from ollama import ResponseError as OllamaResponseError
from openai import APIError as OpenAIAPIError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from studybuddy.llm import Provider, get_llm
from studybuddy.prompts import QUESTION, SYSTEM_PROMPTS


API_KEY_NAMES = ("GROQ_API_KEY", "NVIDIA_API_KEY", "OPENAI_API_KEY")
REQUEST_ERRORS = (
    GroqAPIError,
    OpenAIAPIError,
    OllamaResponseError,
    httpx.HTTPError,
    ValueError,
)


def _redact_error(error: Exception) -> str:
    message = str(error)
    for name in API_KEY_NAMES:
        key = os.getenv(name)
        if key:
            message = message.replace(key, "[REDACTED]")
    return message


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the same StudyBuddy prompts across cloud and local models."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Temperature used for every model and prompt (default: 0.3).",
    )
    parser.add_argument(
        "--include-local",
        action="store_true",
        help="Also run the local Ollama model; this may be slow on CPU.",
    )
    parser.add_argument(
        "--include-cloud-extras",
        action="store_true",
        help="Also run the configured NVIDIA and OpenAI models.",
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    models: list[tuple[str, Provider, str]] = [
        (
            "Groq large",
            "groq",
            os.getenv("GROQ_LARGE_MODEL") or "openai/gpt-oss-120b",
        ),
        (
            "Groq small",
            "groq",
            os.getenv("GROQ_SMALL_MODEL") or "allam-2-7b",
        ),
    ]
    if args.include_cloud_extras:
        models.extend(
            [
                (
                    "NVIDIA",
                    "nvidia",
                    os.getenv("DEFAULT_MODEL") or os.getenv("MODEL_MEDIUM") or "",
                ),
                (
                    "OpenAI",
                    "openai",
                    os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
                ),
            ]
        )
    if args.include_local:
        models.append(
            (
                "Ollama local",
                "ollama",
                os.getenv("OLLAMA_MODEL") or "qwen3.5:4b",
            )
        )

    missing_keys = sorted(
        {
            "groq": "GROQ_API_KEY",
            "nvidia": "NVIDIA_API_KEY",
            "openai": "OPENAI_API_KEY",
        }[provider]
        for _, provider, _ in models
        if provider != "ollama"
        and not os.getenv(
            {
                "groq": "GROQ_API_KEY",
                "nvidia": "NVIDIA_API_KEY",
                "openai": "OPENAI_API_KEY",
            }[provider]
        )
    )
    if missing_keys:
        parser.error("Missing API keys: " + ", ".join(missing_keys))

    if any(provider == "nvidia" and not model for _, provider, model in models):
        parser.error("Set DEFAULT_MODEL or MODEL_MEDIUM to an NVIDIA model ID.")

    for label, provider, model in models:
        try:
            llm = get_llm(
                temperature=args.temperature,
                provider=provider,
                model=model,
            )
        except REQUEST_ERRORS as error:
            print(f"\nMODEL: {label} ({model})")
            print(f"STATUS: ERROR\nERROR: {_redact_error(error)}")
            continue

        for prompt_name, system_prompt in SYSTEM_PROMPTS.items():
            started_at = perf_counter()
            try:
                response = llm.invoke([
                    ("system", system_prompt),
                    ("human", QUESTION),
                ])
            except REQUEST_ERRORS as error:
                elapsed = perf_counter() - started_at
                print(
                    f"\nMODEL: {label} ({model})\n"
                    f"PROMPT: {prompt_name}\n"
                    f"LATENCY_SECONDS: {elapsed:.2f}\n"
                    f"STATUS: ERROR\nERROR: {_redact_error(error)}"
                )
                continue

            elapsed = perf_counter() - started_at
            status = "SUCCESS" if response.content else "EMPTY RESPONSE"

            print(
                f"\n{'=' * 72}\n"
                f"MODEL: {label} ({model})\n"
                f"PROMPT: {prompt_name}\n"
                f"TEMPERATURE: {args.temperature}\n"
                f"QUESTION: {QUESTION}\n"
                f"LATENCY_SECONDS: {elapsed:.2f}\n"
                f"STATUS: {status}\n"
                f"{'=' * 72}"
            )
            print(response.content)


if __name__ == "__main__":
    main()
