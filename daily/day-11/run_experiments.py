"""Run live Day 11 RAG evaluation against the persistent Chroma index and configured LLM."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from studybuddy.llm import get_llm
from studybuddy.rag import ABSTENTION_TEXT, RAGError, ask_question

ANSWERABLE_QUESTIONS = [
    "How does linear regression predict a numeric label and what is the one-feature formula?",
    "What does the Google Natural Language API extract from text?",
    "How does Airbnb use the Translation API?",
    "What is AutoML according to the slides?",
    "What deep learning library did Google create and what programming languages does it provide APIs in?",
]

UNANSWERABLE_QUESTIONS = [
    "What is the capital city of Australia?",
    "How does photosynthesis work in green plants?",
]


def _print_result(question: str, result: dict, expected_data_files: set[str], label: str) -> None:
    sources = result["sources"]
    retrieved_keys = {
        (Path(str(d.metadata.get("source", "unknown"))).name, str(d.metadata.get("page", "N/A")))
        for d in result["retrieved_docs"]
    }
    valid_sources = all(
        src["source"] in expected_data_files and (src["source"], src["page"]) in retrieved_keys
        for src in sources
    )
    print(f"\n[{label}]")
    print(f"QUESTION: {question}")
    print(f"ANSWER: {result['answer']}")
    if sources:
        for src in sources:
            print(f"SOURCE: {src['source']} | PAGE: {src['page']}")
    else:
        print("SOURCE: None | PAGE: None")
    print(f"SOURCE_METADATA_VALID: {valid_sources}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        choices=("ollama", "groq", "openai", "nvidia"),
        help="Override LLM_PROVIDER from .env",
    )
    args = parser.parse_args()
    provider = args.provider or os.getenv("LLM_PROVIDER", "ollama")
    print(f"Using LLM provider: {provider}")
    model = get_llm(temperature=0.0, provider=provider)
    data_files = {p.name for p in (ROOT / "data").iterdir() if p.is_file()}

    print("\n=== Test 1: Five Answerable Questions (k=4, similarity) ===")
    for idx, question in enumerate(ANSWERABLE_QUESTIONS, start=1):
        result = ask_question(question, llm=model, k=4, search_type="similarity")
        _print_result(question, result, data_files, f"A{idx}")

    print("\n=== Test 2: Two Unanswerable Questions (k=4, similarity) ===")
    for idx, question in enumerate(UNANSWERABLE_QUESTIONS, start=1):
        result = ask_question(question, llm=model, k=4, search_type="similarity")
        _print_result(question, result, data_files, f"U{idx}")
        abstained = ABSTENTION_TEXT.lower() in result["answer"].lower()
        print(f"ABSTAINED_CORRECTLY: {abstained}")

    print("\n=== Test 4: Error Handling Quick Checks ===")
    try:
        ask_question("   ", llm=model)
        print("Empty question check: UNEXPECTED SUCCESS")
    except ValueError as err:
        print(f"Empty question check: PASS ({err})")

    try:
        ask_question("What is AutoML?", llm=model, persist_directory=ROOT / "nonexistent_chroma_dir")
        print("Missing vector store check: UNEXPECTED SUCCESS")
    except RAGError as err:
        print(f"Missing vector store check: PASS ({err})")


if __name__ == "__main__":
    main()
