"""Run Day 10 Chroma vector store and retriever tests on actual data/ files."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from studybuddy.kb import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    build_index,
    get_retriever,
)

QUESTIONS = [
    "How are LLMs trained?",
    "What is the role of embeddings in semantic search?",
    "How do AI agents use tools?",
    "What is retrieval-augmented generation (RAG)?",
    "How does a vector database retrieve relevant information?",
]

CORPUS_QUESTIONS = [
    "How does linear regression make predictions and measure error?",
    "What Google Cloud API extracts entities, sentiment, and syntax from text?",
    "How does Airbnb use the Translation API?",
    "What is AutoML and what can you do with it?",
    "How can you build chatbots and conversational interfaces on Google Cloud?",
]

COMPARISON_QUESTION = "What Machine Learning tools and APIs does Google offer?"


def _format_doc(index: int, doc) -> str:
    source = Path(str(doc.metadata.get("source", "unknown"))).name
    page = doc.metadata.get("page", "N/A")
    content = " ".join(doc.page_content.split())
    if len(content) > 350:
        content = content[:347] + "..."
    return f"  [{index}] source={source} | page={page}\n      {content}"


def main() -> None:
    print("=== Test 1: Index Creation ===")
    store = build_index()
    count_after_first = store._collection.count()
    print(f"Collection: {DEFAULT_COLLECTION_NAME}")
    print(f"Persist directory: {DEFAULT_PERSIST_DIRECTORY}")
    print(f"Chunk count after first build_index(): {count_after_first}")
    print(f"Persist directory exists: {Path(DEFAULT_PERSIST_DIRECTORY).exists()}")

    print("\n=== Test 2: Persistence / No Duplicate Indexing ===")
    store_again = build_index()
    count_after_second = store_again._collection.count()
    print(f"Chunk count after second build_index(): {count_after_second}")
    print(f"Duplicates added: {count_after_second - count_after_first}")

    print("\n=== Test 3A: Semantic Search - Original 5 Questions (k=4) ===")
    retriever = get_retriever(k=4, search_type="similarity")
    for q_idx, question in enumerate(QUESTIONS, start=1):
        print(f"\nQ{q_idx}: {question}")
        results = retriever.invoke(question)
        for r_idx, doc in enumerate(results, start=1):
            print(_format_doc(r_idx, doc))

    print("\n=== Test 3B: Semantic Search - Corpus-Adapted 5 Questions (k=4) ===")
    for q_idx, question in enumerate(CORPUS_QUESTIONS, start=1):
        print(f"\nC{q_idx}: {question}")
        results = retriever.invoke(question)
        for r_idx, doc in enumerate(results, start=1):
            print(_format_doc(r_idx, doc))

    print("\n=== Test 4: Compare k=2 vs k=6 ===")
    for k in (2, 6):
        print(f"\n--- k={k} | Question: {COMPARISON_QUESTION} ---")
        results = get_retriever(k=k, search_type="similarity").invoke(COMPARISON_QUESTION)
        print(f"Retrieved {len(results)} chunks:")
        for r_idx, doc in enumerate(results, start=1):
            print(_format_doc(r_idx, doc))

    print("\n=== Test 5: Similarity Search vs MMR (k=4) ===")
    for mode in ("similarity", "mmr"):
        print(f"\n--- search_type={mode} | Question: {COMPARISON_QUESTION} ---")
        results = get_retriever(k=4, search_type=mode).invoke(COMPARISON_QUESTION)
        for r_idx, doc in enumerate(results, start=1):
            print(_format_doc(r_idx, doc))


if __name__ == "__main__":
    main()
