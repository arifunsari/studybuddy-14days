from typing import Optional, Tuple

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda

from studybuddy.llm import get_llm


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
