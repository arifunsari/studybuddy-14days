"""Run the Day 8 PDF, web page, and TXT document experiments."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bs4 import SoupStrainer

os.environ.setdefault("USER_AGENT", "StudyBuddy-Day8-experiment/1.0")

from langchain_community.document_loaders import WebBaseLoader

from studybuddy.chains import summarise_chain
from studybuddy.loaders import load_file
from studybuddy.llm import get_llm
from studybuddy.token_usage import UsageCaptureCallback

PDF_PATH = ROOT / "data" / "linear_regression_quick_guide.pdf"
TXT_PATH = ROOT / "data" / "linear_regression_notes.txt"
WEB_URL = "https://developers.google.com/machine-learning/crash-course/linear-regression"


def show_documents(label: str, documents) -> None:
    print(f"\n## {label}")
    print(f"LangChain Documents: {len(documents)}")
    for index, document in enumerate(documents, start=1):
        print(f"metadata[{index}]: {document.metadata}")
        print(f"characters[{index}]: {len(document.page_content)}")


def show_token_usage(capture: UsageCaptureCallback) -> None:
    if capture.llm_calls and capture.metadata_calls == capture.llm_calls:
        print(
            "provider token usage: "
            f"input={capture.input_tokens}, output={capture.output_tokens}, "
            f"total={capture.total_tokens}"
        )
    else:
        print(
            "provider token usage: unavailable for all calls "
            f"(calls={capture.llm_calls}, calls_with_metadata={capture.metadata_calls})"
        )


def summarize(label: str, documents, method: str, *, chunk_size: int) -> None:
    capture = UsageCaptureCallback()
    started = time.perf_counter()
    model = get_llm()
    if (os.getenv("LLM_PROVIDER") or "groq").strip().lower() == "ollama":
        # Keep the local experiment concise while using the configured model.
        model = model.bind(options={"num_predict": 150})
    result = summarise_chain(
        documents,
        llm=model,
        method=method,
        chunk_size=chunk_size,
        chunk_overlap=min(200, max(0, chunk_size // 10)),
        config={"callbacks": [capture]},
    )
    elapsed = time.perf_counter() - started
    print(f"\n## {label} summary ({result.method})")
    print(f"source chunks: {result.chunk_count}")
    print(f"elapsed seconds: {elapsed:.2f}")
    show_token_usage(capture)
    print(result.summary)


def main() -> None:
    pdf_documents = load_file(PDF_PATH)
    show_documents("PDF", pdf_documents)
    summarize("PDF", pdf_documents, "Map-Reduce", chunk_size=500)

    try:
        web_documents = WebBaseLoader(
            web_paths=(WEB_URL,),
            requests_kwargs={"timeout": 20},
            raise_for_status=True,
            bs_kwargs={"parse_only": SoupStrainer(["main", "article"])},
            show_progress=False,
        ).load()
        show_documents("Web page", web_documents)
        summarize("Web page", web_documents, "Stuff", chunk_size=7000)
    except Exception as error:
        print("\n## Web page experiment incomplete")
        print(f"actual error: {type(error).__name__}: {error}")

    text_documents = load_file(TXT_PATH)
    show_documents("TXT", text_documents)


if __name__ == "__main__":
    main()
