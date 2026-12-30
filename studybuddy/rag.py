"""Retrieval-Augmented Generation (RAG) pipeline with source attribution for StudyBuddy."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional, TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig, RunnablePassthrough

from studybuddy.kb import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    get_retriever,
)
from studybuddy.llm import get_llm

ABSTENTION_TEXT = "I don't know from these notes."

RAG_SYSTEM_PROMPT = f"""You are StudyBuddy, a helpful and strictly grounded study assistant.

Answer the user's question ONLY using the supplied document context below.

Rules you MUST follow:
1. Use ONLY facts explicitly present in the supplied context.
2. Do NOT use outside knowledge or assumptions to fill in missing information.
3. If the answer is not fully supported by the supplied context, respond with EXACTLY:
{ABSTENTION_TEXT}
4. Keep answers clear, accurate, and beginner-friendly.
5. Cite the actual source filename and page number from the context headers (for example: `[Source: example.pdf | Page: 5]`).
6. Never invent source filenames or page numbers. If a page is listed as `N/A`, write `Page: N/A` or omit the number honestly.
7. If multiple chunks support the answer, cite each relevant source.

Context:
{{context}}"""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


class SourceCitation(TypedDict):
    """A single deduplicated source reference for a retrieved passage."""

    source: str
    page: str


class RAGResponse(TypedDict):
    """Structured output returned by :func:`ask_question`."""

    answer: str
    sources: list[SourceCitation]
    retrieved_docs: list[Document]


class RAGError(RuntimeError):
    """A clear, user-facing error raised when RAG retrieval cannot proceed."""


def _source_filename(metadata: dict[str, Any]) -> str:
    raw = metadata.get("source")
    if not raw or not str(raw).strip():
        return "unknown"
    return Path(str(raw)).name


def _source_page(metadata: dict[str, Any]) -> str:
    page = metadata.get("page")
    if page is None or str(page).strip() == "":
        return "N/A"
    return str(page)


def format_docs(docs: Iterable[Document]) -> str:
    """Format retrieved LangChain Documents with source filename and page metadata."""
    sections: list[str] = []
    for doc in docs:
        metadata = doc.metadata if isinstance(doc.metadata, dict) else {}
        source = _source_filename(metadata)
        page = _source_page(metadata)
        content = (doc.page_content or "").strip()
        if not content:
            continue
        sections.append(f"[Source: {source} | Page: {page}]\n\n{content}")
    return "\n\n---\n\n".join(sections)


def extract_sources(docs: Iterable[Document]) -> list[SourceCitation]:
    """Extract deduplicated source filename/page pairs in retrieval order."""
    seen: set[tuple[str, str]] = set()
    citations: list[SourceCitation] = []
    for doc in docs:
        metadata = doc.metadata if isinstance(doc.metadata, dict) else {}
        source = _source_filename(metadata)
        page = _source_page(metadata)
        key = (source, page)
        if key not in seen:
            seen.add(key)
            citations.append({"source": source, "page": page})
    return citations


def _ensure_persist_directory(persist_directory: str | Path) -> Path:
    path = Path(persist_directory)
    if not path.exists() or not any(path.iterdir()):
        raise RAGError(
            "The StudyBuddy knowledge base index was not found. "
            "Run `python daily/day-10/run_experiments.py` (or `build_index()`) first."
        )
    return path


def _load_retriever(
    *,
    k: int = 4,
    search_type: str = "similarity",
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    retriever: Optional[Runnable] = None,
) -> Runnable:
    if retriever is not None:
        return retriever
    _ensure_persist_directory(persist_directory)
    return get_retriever(
        k=k,
        search_type=search_type,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )


def build_rag_chain(
    retriever: Optional[Runnable] = None,
    llm: Optional[Runnable] = None,
    *,
    k: int = 4,
    search_type: str = "similarity",
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Runnable:
    """Build a reusable LCEL RAG chain: Retriever -> Format -> Prompt -> LLM -> Text."""
    active_retriever = _load_retriever(
        k=k,
        search_type=search_type,
        persist_directory=persist_directory,
        collection_name=collection_name,
        retriever=retriever,
    )
    model = llm if llm is not None else get_llm(temperature=0.0)
    return (
        {
            "context": active_retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | RAG_PROMPT
        | model
        | StrOutputParser()
    )


class _LazyRAGChain:
    """Lazy wrapper exposing ``rag_chain.invoke(question)`` without import-time I/O."""

    def invoke(
        self,
        question: str,
        config: Optional[RunnableConfig] = None,
    ) -> str:
        chain = build_rag_chain()
        return chain.invoke(question, config=config)


rag_chain = _LazyRAGChain()


def ask_question(
    question: str,
    *,
    retriever: Optional[Runnable] = None,
    llm: Optional[Runnable] = None,
    k: int = 4,
    search_type: str = "similarity",
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    config: Optional[RunnableConfig] = None,
) -> RAGResponse:
    """Answer a question strictly from indexed StudyBuddy notes with verified sources.

    Returns a dictionary containing:
    - ``answer``: grounded text answer (or exact abstention phrase if unsupported)
    - ``sources``: deduplicated list of ``{"source": filename, "page": page}``
    - ``retrieved_docs``: exact LangChain Documents passed to the LLM
    """
    if not isinstance(question, str):
        raise ValueError("Question must be a text string.")
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Please enter a question before asking StudyBuddy.")

    active_retriever = _load_retriever(
        k=k,
        search_type=search_type,
        persist_directory=persist_directory,
        collection_name=collection_name,
        retriever=retriever,
    )
    try:
        retrieved_docs = list(active_retriever.invoke(cleaned_question))
    except RAGError:
        raise
    except Exception as error:
        raise RAGError(
            "Could not search the StudyBuddy vector database. "
            "Verify that the Chroma index exists and is readable."
        ) from error

    if not retrieved_docs:
        return {
            "answer": ABSTENTION_TEXT,
            "sources": [],
            "retrieved_docs": [],
        }

    context = format_docs(retrieved_docs)
    if not context.strip():
        return {
            "answer": ABSTENTION_TEXT,
            "sources": [],
            "retrieved_docs": retrieved_docs,
        }

    model = llm if llm is not None else get_llm(temperature=0.0)
    chain = RAG_PROMPT | model | StrOutputParser()
    answer = chain.invoke(
        {"context": context, "question": cleaned_question},
        config=config,
    )
    return {
        "answer": answer.strip(),
        "sources": extract_sources(retrieved_docs),
        "retrieved_docs": retrieved_docs,
    }
