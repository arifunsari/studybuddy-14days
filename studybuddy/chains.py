
from typing import Optional, Tuple

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.runnables import RunnableConfig

from studybuddy.llm import get_llm
from studybuddy.schemas import FlashcardSet, QuizSet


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
