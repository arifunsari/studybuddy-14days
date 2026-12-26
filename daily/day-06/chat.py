import sys
from pathlib import Path

import httpx
from ollama import RequestError, ResponseError
from openai import OpenAIError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from studybuddy.chat import chat


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("StudyBuddy: Hi! I'm your study assistant. Type 'exit' or 'quit' to end.")
    history = []
    while True:
        try:
            user_text = input("You: ").strip()
        except EOFError:
            print("\nStudyBuddy: Goodbye. Happy studying!")
            return 0
        except KeyboardInterrupt:
            print("\nStudyBuddy: Goodbye. Happy studying!")
            return 0

        if user_text.lower() in {"exit", "quit"}:
            print("StudyBuddy: Goodbye. Happy studying!")
            return 0
        if not user_text:
            print("StudyBuddy: Please enter a question or message.")
            continue

        try:
            response, history = chat(history, user_text)
        except (OpenAIError, RequestError, ResponseError, httpx.HTTPError, ValueError):
            print(
                "StudyBuddy: I couldn't reach the configured model. "
                "Please check your provider settings and try again."
            )
            continue

        print(f"StudyBuddy: {response.content}")


if __name__ == "__main__":
    raise SystemExit(main())
