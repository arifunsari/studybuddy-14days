import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from studybuddy.llm import get_llm
from studybuddy.prompts import QUESTION, SYSTEM_PROMPTS


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare StudyBuddy system prompts and model temperatures."
    )
    parser.add_argument(
        "--provider",
        choices=("groq", "ollama", "openai", "both"),
        default=None,
        help="Override LLM_PROVIDER; 'both' runs Groq and OpenAI.",
    )
    args = parser.parse_args()
    providers = ("groq", "openai") if args.provider == "both" else (args.provider,)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    for provider in providers:
        provider_name = provider or os.getenv("LLM_PROVIDER") or "groq"
        for prompt_name, system_prompt in SYSTEM_PROMPTS.items():
            for temperature in (0, 1):
                response = get_llm(
                    temperature=temperature, provider=provider
                ).invoke([
                    ("system", system_prompt),
                    ("human", QUESTION),
                ])
                print(
                    f"\n{'=' * 60}\n"
                    f"PROVIDER: {provider_name}\n"
                    f"PROMPT: {prompt_name}\n"
                    f"TEMPERATURE: {temperature}\n"
                    f"QUESTION: {QUESTION}\n"
                    f"{'=' * 60}"
                )
                print(response.content)


if __name__ == "__main__":
    main()
