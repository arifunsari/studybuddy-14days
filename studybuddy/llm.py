import os
from typing import Literal, Union

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

load_dotenv()

Provider = Literal["groq", "openai"]
ChatModel = Union[ChatGroq, ChatOpenAI]


def get_llm(
    temperature: float = 0.3, provider: Provider = "groq"
) -> ChatModel:
    """Create a chat model using the selected provider's environment settings."""
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Add it to the .env file in the project root."
            )

        return ChatGroq(
            model=os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b",
            api_key=api_key,
            temperature=temperature,
            max_tokens=512,
        )

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Add it to the .env file in the project root."
            )

        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
            api_key=api_key,
            temperature=temperature,
            max_tokens=512,
        )

    raise ValueError(f"Unsupported provider: {provider!r}. Choose 'groq' or 'openai'.")
