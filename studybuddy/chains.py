
from dataclasses import dataclass
from typing import Optional, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.runnables import RunnableConfig
from langchain_text_splitters import RecursiveCharacterTextSplitter

from studybuddy.llm import get_llm
from studybuddy.schemas import FlashcardSet, QuizSet
from studybuddy.token_usage import estimate_input_tokens


@dataclass(frozen=True)
class SummaryResult:
    summary: str
    method: str
    document_count: int
    chunk_count: int


class SummarizationError(ValueError):
    """A clear, user-facing document summarisation error."""


def select_summary_method(
    text: str,
    method: str,
    *,
    chunk_size: int = 4000,
    context_window_tokens: int = 4096,
) -> str:
    """Resolve Auto to Stuff or Map-Reduce using a conservative token estimate."""
    normalized = method.strip().lower().replace("-", "_")
    if normalized not in {"auto", "stuff", "map_reduce"}:
        raise ValueError("Choose Auto, Stuff, or Map-Reduce summarisation.")
    if chunk_size < 1 or context_window_tokens < 1024:
        raise ValueError("Chunk and context budgets must be positive and safe.")
    fits_stuff = (
        len(text) <= chunk_size
        and estimate_input_tokens(text) + 256 + 512 <= context_window_tokens
    )
    if normalized == "auto":
        return "Stuff" if fits_stuff else "Map-Reduce"
    if normalized == "stuff" and not fits_stuff:
        raise SummarizationError(
            "This document is above the safe Stuff context budget. "
            "Choose Map-Reduce or increase the configured context budget."
        )
    return "Stuff" if normalized == "stuff" else "Map-Reduce"


def split_documents(
    documents: list[Document], chunk_size: int = 4000, chunk_overlap: int = 300
) -> list[Document]:
    """Split documents with the same settings used by Map-Reduce summaries."""
    if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
            and block.get("type") in {"text", "output_text"}
            and isinstance(block.get("text"), str)
        )
    return ""


def _summarize_text(model: Runnable, text: str, config: Optional[RunnableConfig]) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are StudyBuddy, a careful study assistant. Summarize only "
                "the supplied material. Organize the answer under these exact "
                "headings: Key Takeaways, Main Concepts, Important Points. "
                "Use exactly one bullet under each heading, with at most 12 words "
                "per bullet. Keep the entire answer under 70 words and preserve "
                "the most important definitions and facts. "
                "Do not invent details.",
            ),
            ("human", "Summarize this study material:\n\n{text}"),
        ]
    )
    response = (prompt | model).invoke({"text": text}, config=config)
    summary = _content_text(response.content if hasattr(response, "content") else response)
    if not summary.strip():
        raise SummarizationError("The model returned an empty summary. Please try again.")
    return summary.strip()


def summarise_chain(
    documents: list[Document],
    llm: Optional[Runnable] = None,
    *,
    method: str = "stuff",
    chunk_size: int = 4000,
    chunk_overlap: int = 300,
    context_window_tokens: int = 4096,
    config: Optional[RunnableConfig] = None,
) -> SummaryResult:
    """Summarise loaded Documents with Stuff or hierarchical Map-Reduce.

    Stuff accepts one prompt only when the combined content is no larger than
    ``chunk_size`` characters. Map-Reduce maps each text chunk, then repeatedly
    reduces bounded groups of those summaries until one final summary remains.
    """
    normalized_method = method.strip().lower().replace("-", "_")
    if normalized_method not in {"auto", "stuff", "map_reduce"}:
        raise ValueError("Choose Auto, Stuff, or Map-Reduce summarisation.")
    if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size.")
    if context_window_tokens < 1024:
        raise ValueError("The context window budget must be at least 1024 tokens.")
    if not documents:
        raise SummarizationError("No readable documents were found to summarise.")

    text = "\n\n".join(
        document.page_content.strip()
        for document in documents
        if document.page_content and document.page_content.strip()
    )
    if not text:
        raise SummarizationError("The selected document has no extractable text.")

    model = llm if llm is not None else get_llm()
    effective_chunk_size = min(
        chunk_size,
        max(500, int((context_window_tokens - 768) * 2.5)),
    )
    effective_overlap = min(chunk_overlap, max(0, effective_chunk_size - 1))
    chunks = split_documents(documents, effective_chunk_size, effective_overlap)
    # Reserve room for the prompt and generated summary. The token estimator is
    # intentionally conservative because providers expose different tokenizers.
    selected_method = select_summary_method(
        text,
        normalized_method,
        chunk_size=chunk_size,
        context_window_tokens=context_window_tokens,
    )
    normalized_method = selected_method.lower().replace("-", "_")
    if normalized_method == "stuff":
        summary = _summarize_text(model, text, config)
        return SummaryResult(summary, "Stuff", len(documents), 1)

    mapped = [_summarize_text(model, chunk.page_content, config) for chunk in chunks]
    if not mapped:
        raise SummarizationError("No text chunks could be extracted from this document.")

    while True:
        # Summaries are much shorter than source chunks, so reduce with a
        # bounded but wider window and no overlap to guarantee progress.
        reduce_size = max(effective_chunk_size, 300)
        reducer = RecursiveCharacterTextSplitter(
            chunk_size=reduce_size,
            chunk_overlap=0,
        )
        groups = reducer.split_text("\n\n".join(mapped))
        if len(groups) == 1:
            summary = _summarize_text(model, groups[0], config)
            break
        if len(groups) >= len(mapped):
            raise SummarizationError(
                "The map summaries are too large to combine safely. Try a larger "
                "chunk size or use shorter source documents."
            )
        mapped = [
            _summarize_text(model, group, config)
            for group in groups
        ]

    return SummaryResult(summary, "Map-Reduce", len(documents), len(chunks))


def build_chains(
    llm: Optional[Runnable] = None,
) -> Tuple[Runnable, Runnable]:
    """Build the explanation and study chains using one shared chat model."""
    model = llm if llm is not None else get_llm()
    output_parser = StrOutputParser()

    explanation_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful AI tutor.\n\n"
                "Explain the requested topic for a {level} learner.\n\n"
                "Use simple, accurate language appropriate for "
                "the learner's level.\n\n"
                "Keep the explanation under 120 words.\n\n"
                "Include one practical example when appropriate.\n\n"
                "Avoid unnecessary jargon.",
            ),
            ("human", "Explain {topic}."),
        ]
    )
    explain_chain = explanation_prompt | model | output_parser

    revision_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a study assistant.\n\n"
                "Convert the following explanation into exactly "
                "three short revision bullet points.\n\n"
                "Rules:\n\n"
                "1. Return exactly three bullet points.\n"
                "2. Keep each point concise.\n"
                "3. Preserve factual accuracy.\n"
                "4. Do not introduce unrelated information.\n"
                "5. Use beginner-friendly language.",
            ),
            ("human", "Explanation:\n{text}"),
        ]
    )
    study_chain = (
        explain_chain
        | RunnableLambda(lambda text: {"text": text})
        | revision_prompt
        | model
        | output_parser
    )

    return explain_chain, study_chain


def make_flashcards(
    topic: str,
    llm: Optional[Runnable] = None,
    *,
    config: Optional[RunnableConfig] = None,
) -> FlashcardSet:
    """Generate and validate exactly five flashcards for a topic."""
    model = llm if llm is not None else get_llm()
    structured_model = model.with_structured_output(FlashcardSet)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an educational flashcard generator. "
                "Create exactly five accurate and useful flashcards.",
            ),
            ("human", "Create five flashcards about: {topic}"),
        ]
    )

    result = (prompt | structured_model).invoke({"topic": topic}, config=config)
    return FlashcardSet.model_validate(result)


def make_quiz(
    topic: str,
    llm: Optional[Runnable] = None,
) -> QuizSet:
    """Generate and validate exactly three quiz questions for a topic."""
    model = llm if llm is not None else get_llm()
    structured_model = model.with_structured_output(QuizSet)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a professional quiz generator. "
                "Create exactly three questions. "
                "Every question must have exactly four options. "
                "The correct_index must be between 0 and 3. "
                "Ensure the correct answer matches the selected index.",
            ),
            ("human", "Create a quiz about: {topic}"),
        ]
    )

    result = (prompt | structured_model).invoke({"topic": topic})
    return QuizSet.model_validate(result)
