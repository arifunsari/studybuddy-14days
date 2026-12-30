import importlib
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from studybuddy.rag import (
    ABSTENTION_TEXT,
    RAGError,
    ask_question,
    build_rag_chain,
    extract_sources,
    format_docs,
)


def test_format_docs_includes_source_page_and_handles_missing_metadata():
    docs = [
        Document(
            page_content="AutoML fine-tunes pre-trained models.",
            metadata={"source": "data/Machine_Intelligence.pdf", "page": 55},
        ),
        Document(
            page_content="Linear regression uses weights and bias.",
            metadata={"source": "data/linear_regression_notes.txt"},
        ),
        Document(page_content="No metadata here.", metadata={}),
        Document(page_content="   ", metadata={"source": "empty.txt", "page": 1}),
    ]

    formatted = format_docs(docs)

    assert "[Source: Machine_Intelligence.pdf | Page: 55]\n\nAutoML fine-tunes pre-trained models." in formatted
    assert "[Source: linear_regression_notes.txt | Page: N/A]\n\nLinear regression uses weights and bias." in formatted
    assert "[Source: unknown | Page: N/A]\n\nNo metadata here." in formatted
    assert "empty.txt" not in formatted


def test_extract_sources_deduplicates_and_preserves_order():
    docs = [
        Document(page_content="A", metadata={"source": "data/guide.pdf", "page": 2}),
        Document(page_content="B", metadata={"source": "data/guide.pdf", "page": 2}),
        Document(page_content="C", metadata={"source": "data/notes.txt"}),
        Document(page_content="D", metadata={"source": "data/guide.pdf", "page": 5}),
    ]

    assert extract_sources(docs) == [
        {"source": "guide.pdf", "page": "2"},
        {"source": "notes.txt", "page": "N/A"},
        {"source": "guide.pdf", "page": "5"},
    ]


def test_build_rag_chain_pipes_retriever_prompt_and_llm():
    docs = [
        Document(
            page_content="Natural Language API extracts entities, sentiment, and syntax.",
            metadata={"source": "data/slides.pdf", "page": 29},
        )
    ]
    seen_prompts = []

    def fake_llm(prompt_value):
        seen_prompts.append(prompt_value.to_string())
        return AIMessage(content="Natural Language API [Source: slides.pdf | Page: 29]")

    chain = build_rag_chain(
        retriever=RunnableLambda(lambda q: docs),
        llm=RunnableLambda(fake_llm),
    )

    answer = chain.invoke("Which API extracts entities?")

    assert "slides.pdf" in answer
    assert "Page: 29" in answer
    assert "Natural Language API extracts entities, sentiment, and syntax." in seen_prompts[0]
    assert "Which API extracts entities?" in seen_prompts[0]


def test_ask_question_returns_grounded_answer_sources_and_docs():
    docs = [
        Document(
            page_content="AutoML fine-tunes pre-trained models with your own datasets.",
            metadata={"source": "data/google_ml.pdf", "page": 55},
        ),
        Document(
            page_content="Extra chunk from same page.",
            metadata={"source": "data/google_ml.pdf", "page": 55},
        ),
    ]
    fake_llm = RunnableLambda(
        lambda _: AIMessage(content="AutoML fine-tunes pre-trained models [Source: google_ml.pdf | Page: 55].")
    )

    result = ask_question(
        "What is AutoML?",
        retriever=RunnableLambda(lambda q: docs),
        llm=fake_llm,
    )

    assert "AutoML" in result["answer"]
    assert result["sources"] == [{"source": "google_ml.pdf", "page": "55"}]
    assert len(result["retrieved_docs"]) == 2


def test_ask_question_abstains_when_no_docs_retrieved():
    llm_called = []
    result = ask_question(
        "Who won the 2026 World Cup?",
        retriever=RunnableLambda(lambda q: []),
        llm=RunnableLambda(lambda _: llm_called.append(True) or AIMessage(content="wrong")),
    )

    assert result["answer"] == ABSTENTION_TEXT
    assert result["sources"] == []
    assert result["retrieved_docs"] == []
    assert not llm_called


@pytest.mark.parametrize("bad_question", ["", "   \n\t  "])
def test_ask_question_rejects_empty_question(bad_question):
    with pytest.raises(ValueError, match="enter a question"):
        ask_question(bad_question, retriever=RunnableLambda(lambda q: []))


def test_ask_question_raises_clear_error_for_missing_vector_store(tmp_path):
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(RAGError, match="knowledge base index was not found"):
        ask_question("What is AutoML?", persist_directory=missing_dir)


def test_ask_question_wraps_retriever_failure():
    def broken_retriever(_):
        raise RuntimeError("disk I/O failure")

    with pytest.raises(RAGError, match="Could not search the StudyBuddy vector database"):
        ask_question("What is AutoML?", retriever=RunnableLambda(broken_retriever))


def test_ask_question_propagates_llm_failure():
    docs = [Document(page_content="Some text.", metadata={"source": "a.pdf", "page": 1})]

    def broken_llm(_):
        raise ConnectionError("LLM offline")

    with pytest.raises(ConnectionError, match="LLM offline"):
        ask_question(
            "What is this?",
            retriever=RunnableLambda(lambda q: docs),
            llm=RunnableLambda(broken_llm),
        )


def test_streamlit_ask_my_notes_mode(monkeypatch):
    settings = importlib.import_module("studybuddy.model_settings")
    llm = importlib.import_module("studybuddy.llm")
    rag = importlib.import_module("studybuddy.rag")

    monkeypatch.setattr(settings, "list_ollama_models", lambda: ["qwen3.5:4b"])
    monkeypatch.setattr(settings, "missing_provider_setting", lambda _: None)
    monkeypatch.setattr(llm, "get_cached_llm", lambda provider, model: object())

    monkeypatch.setattr(
        rag,
        "ask_question",
        lambda q, llm=None, config=None: {
            "answer": "AutoML fine-tunes pre-trained models [Source: google_ml.pdf | Page: 55].",
            "sources": [{"source": "google_ml.pdf", "page": "55"}],
            "retrieved_docs": [],
        },
    )

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    app.radio[0].set_value("Ask My Notes").run(timeout=30)
    assert not app.exception
    app.chat_input[0].set_value("What is AutoML?").run(timeout=30)
    assert not app.exception
    assert len(app.session_state.rag_history) == 1
    assert any(exp.label == "Sources Used" for exp in app.expander)
    assert any("AutoML fine-tunes pre-trained models" in item.value for item in app.markdown)
