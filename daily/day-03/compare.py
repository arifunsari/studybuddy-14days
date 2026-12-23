import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from studybuddy.llm import Provider, get_llm
from studybuddy.prompts import QUESTION, SYSTEM_PROMPTS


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
    if args.include_local:
        models.append(
            (
                "Ollama local",
                "ollama",
                os.getenv("OLLAMA_MODEL") or "qwen3.5:4b",
            )
        )

    for label, provider, model in models:
        for prompt_name, system_prompt in SYSTEM_PROMPTS.items():
            started_at = perf_counter()
            response = get_llm(
                temperature=args.temperature,
                provider=provider,
                model=model,
            ).invoke([
                ("system", system_prompt),
                ("human", QUESTION),
            ])
            elapsed = perf_counter() - started_at

            print(
                f"\n{'=' * 72}\n"
                f"MODEL: {label} ({model})\n"
                f"PROMPT: {prompt_name}\n"
                f"TEMPERATURE: {args.temperature}\n"
                f"QUESTION: {QUESTION}\n"
                f"LATENCY_SECONDS: {elapsed:.2f}\n"
                f"{'=' * 72}"
            )
            print(response.content)


if __name__ == "__main__":
    main()
