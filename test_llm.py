import argparse
import sys

from studybuddy.llm import get_llm
from studybuddy.prompts import SYSTEM_PROMPTS


QUESTION = "What is an AI Agent?"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare StudyBuddy system prompts and model temperatures."
    )
    parser.add_argument(
        "--provider",
        choices=("groq", "openai", "both"),
        default="groq",
        help="Provider to use (default: groq). 'both' requires both API keys.",
    )
    args = parser.parse_args()
    providers = ("groq", "openai") if args.provider == "both" else (args.provider,)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    for provider in providers:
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
                    f"PROVIDER: {provider}\n"
                    f"PROMPT: {prompt_name}\n"
                    f"TEMPERATURE: {temperature}\n"
                    f"QUESTION: {QUESTION}\n"
                    f"{'=' * 60}"
                )
                print(response.content)


if __name__ == "__main__":
    main()
