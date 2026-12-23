import os
from typing import Literal, Optional, Union

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

load_dotenv()

Provider = Literal["groq", "openai", "ollama"]
ChatModel = Union[ChatGroq, ChatOpenAI, ChatOllama]


def get_llm(
    temperature: float = 0.3,
    provider: Optional[Provider] = None,
    model: Optional[str] = None,
) -> ChatModel:
    """Create the configured chat model, using LLM_PROVIDER unless overridden."""
    selected_provider = (
        provider or os.getenv("LLM_PROVIDER") or "groq"
    ).strip().lower()

    if selected_provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Add it to the .env file in the project root."
            )

        return ChatGroq(
            model=model or os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b",
            api_key=api_key,
            temperature=temperature,
            max_tokens=512,
        )

    if selected_provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Add it to the .env file in the project root."
            )

        return ChatOpenAI(
            model=model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
            api_key=api_key,
            temperature=temperature,
            max_tokens=512,
        )

    if selected_provider == "ollama":
        return ChatOllama(
            model=model or os.getenv("OLLAMA_MODEL") or "qwen3.5:4b",
            base_url=os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434",
            temperature=temperature,
            num_predict=512,
            reasoning=False,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {selected_provider!r}. "
        "Choose 'groq', 'ollama', or 'openai'."
    )
