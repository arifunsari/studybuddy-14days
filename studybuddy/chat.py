from typing import List, Optional, Tuple

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig

from studybuddy.llm import get_llm

SYSTEM_PROMPT = (
    "You are StudyBuddy, a friendly and encouraging study assistant. "
    "Explain concepts in beginner-friendly language and help students prepare "
    "for exams. End explanations with a short check-your-understanding "
    "question. Do not invent personal information or claim to remember "
    "anything that is not present in the supplied conversation history."
)
MAX_HISTORY_MESSAGES = 4


def _user_facing_text(content: object) -> str:
    """Extract displayable text from LangChain's string or block content."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    text_blocks = []
    for block in content:
        if isinstance(block, str):
            text_blocks.append(block)
        elif isinstance(block, dict) and block.get("type") in {
            "text",
            "output_text",
        }:
            text = block.get("text")
            if isinstance(text, str):
                text_blocks.append(text)
    return "".join(text_blocks)


def _trim_history(history: List[BaseMessage]) -> None:
    if len(history) > MAX_HISTORY_MESSAGES + 1:
        history[:] = [history[0], *history[-MAX_HISTORY_MESSAGES:]]


def chat(
    history: Optional[List[BaseMessage]],
    user_text: str,
    *,
    llm: Optional[Runnable] = None,
    config: Optional[RunnableConfig] = None,
) -> Tuple[AIMessage, List[BaseMessage]]:
    """Send a user message with recent conversation history to the configured LLM."""
    if not isinstance(user_text, str):
        raise TypeError("user_text must be a string.")
    user_text = user_text.strip()
    if not user_text:
        raise ValueError("user_text cannot be empty.")

    if history is None:
        history = []
    if not isinstance(history, list):
        raise TypeError("history must be a list of LangChain messages or None.")
    if any(
        not isinstance(message, (SystemMessage, HumanMessage, AIMessage))
        for message in history
    ):
        raise TypeError("history may contain only system, human, and AI messages.")

    updated_history: List[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT),
        *(
            message
            for message in history
            if not isinstance(message, SystemMessage)
        ),
    ]
    _trim_history(updated_history)
    updated_history.append(HumanMessage(content=user_text))
    _trim_history(updated_history)

    model = llm if llm is not None else get_llm()
    response = (
        model.invoke(updated_history, config=config)
        if config is not None
        else model.invoke(updated_history)
    )
    if not isinstance(response, AIMessage):
        raise TypeError("The configured chat model must return an AIMessage.")

    # Some providers return reasoning and answer blocks together in content.
    # Keep only explicit text blocks so internal reasoning metadata never
    # reaches the chat UI or is fed back as conversation history.
    response = response.model_copy(
        update={"content": _user_facing_text(response.content)}
    )

    updated_history.append(response)
    _trim_history(updated_history)
    history[:] = updated_history
    return response, history
