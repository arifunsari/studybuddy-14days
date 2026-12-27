import os
from functools import lru_cache
from typing import Literal, Optional, Union

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()

Provider = Literal["groq", "openai", "ollama", "nvidia"]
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
            model=model or os.getenv("OPENAI_MODEL") or "gpt-6-luna",
            api_key=api_key,
            temperature=None,
            max_tokens=512,
            timeout=60,
            max_retries=2,
            use_responses_api=True,
            reasoning={"effort": "low"},
        )

    if selected_provider == "ollama":
        return ChatOllama(
            model=model or os.getenv("OLLAMA_MODEL") or "qwen3.5:4b",
            base_url=os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434",
            temperature=temperature,
            num_predict=512,
            reasoning=False,
        )

    if selected_provider == "nvidia":
        api_key = os.getenv("NVIDIA_API_KEY")
        if not api_key:
            raise ValueError(
                "NVIDIA_API_KEY is missing. Add it to the .env file in the project root."
            )

        model_name = model or os.getenv("DEFAULT_MODEL") or os.getenv("MODEL_MEDIUM")
        if not model_name:
            raise ValueError(
                "DEFAULT_MODEL or MODEL_MEDIUM must name an NVIDIA API Catalog model."
            )

        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=os.getenv("NVIDIA_BASE_URL")
            or "https://integrate.api.nvidia.com/v1",
            temperature=temperature,
            max_tokens=512,
            timeout=60,
            max_retries=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {selected_provider!r}. "
        "Choose 'groq', 'ollama', 'openai', or 'nvidia'."
    )


@lru_cache(maxsize=16)
def get_cached_llm(
    provider: str,
    model: str,
    temperature: float = 0.3,
) -> ChatModel:
    """Reuse a model only for its exact provider/model/temperature selection."""
    return get_llm(temperature=temperature, provider=provider, model=model)
