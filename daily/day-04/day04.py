import sys
from pathlib import Path

from openai import OpenAIError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from studybuddy.chains import build_chains
from studybuddy.llm import get_llm


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 33)
    print("DAY 04 - LANGCHAIN WORKFLOWS")
    print("=" * 33)
    print("\nMODEL PROVIDER:\nNVIDIA")

    try:
        llm = get_llm(provider="nvidia")
        explain_chain, study_chain = build_chains(llm)

        print("\nEXPLAIN CHAIN TEST")
        print("Topic: Embeddings\nLevel: School")
        explanation = explain_chain.invoke(
            {"level": "school", "topic": "embeddings"}
        )
        print(f"\nExplanation:\n{explanation}")

        topics = [
            {"level": "college", "topic": "tokens"},
            {"level": "college", "topic": "temperature"},
            {"level": "college", "topic": "context window"},
        ]
        results = study_chain.batch(topics, config={"max_concurrency": 1})

        print("\n" + "=" * 33)
        print("STUDY CHAIN BATCH RESULTS")
        for index, (topic, result) in enumerate(zip(topics, results), start=1):
            print(f"\nTopic {index}: {topic['topic'].title()}")
            print(f"\nRevision Points:\n{result}")

        print("\n" + "=" * 33)
        print("DAY 04 COMPLETED")
        return 0
    except (OpenAIError, ValueError) as error:
        print(f"\nNVIDIA setup or request failed: {error}", file=sys.stderr)
        print(
            "Check NVIDIA_API_KEY, DEFAULT_MODEL (or MODEL_MEDIUM), "
            "and your NVIDIA trial access. No provider fallback was used.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
