import os
import unittest
from unittest.mock import patch

from studybuddy.llm import get_llm


class GetLlmTests(unittest.TestCase):
    @patch("studybuddy.llm.ChatGroq")
    def test_groq_is_default_and_uses_configured_settings(self, chat_groq):
        with patch.dict(
            os.environ,
            {
                "GROQ_API_KEY": "test-groq-key",
                "GROQ_MODEL": "test-groq-model",
            },
            clear=True,
        ):
            result = get_llm(temperature=2)

        chat_groq.assert_called_once_with(
            model="test-groq-model",
            api_key="test-groq-key",
            temperature=2,
            max_tokens=512,
        )
        self.assertIs(result, chat_groq.return_value)

    @patch("studybuddy.llm.ChatOpenAI")
    def test_openai_uses_its_own_settings(self, chat_openai):
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "test-openai-key",
                "OPENAI_MODEL": "test-openai-model",
            },
            clear=True,
        ):
            result = get_llm(temperature=1, provider="openai")

        chat_openai.assert_called_once_with(
            model="test-openai-model",
            api_key="test-openai-key",
            temperature=1,
            max_tokens=512,
        )
        self.assertIs(result, chat_openai.return_value)

    def test_missing_selected_provider_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY is missing"):
                get_llm(provider="openai")

    @patch("studybuddy.llm.ChatOpenAI")
    def test_nvidia_uses_its_key_base_url_and_configured_model(self, chat_openai):
        with patch.dict(
            os.environ,
            {
                "NVIDIA_API_KEY": "test-nvidia-key",
                "NVIDIA_BASE_URL": "https://example.test/v1",
                "DEFAULT_MODEL": "nvidia/test-model",
            },
            clear=True,
        ):
            result = get_llm(temperature=0.2, provider="nvidia")

        chat_openai.assert_called_once_with(
            model="nvidia/test-model",
            api_key="test-nvidia-key",
            base_url="https://example.test/v1",
            temperature=0.2,
            max_tokens=512,
            timeout=60,
            max_retries=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertIs(result, chat_openai.return_value)

    @patch("studybuddy.llm.ChatOllama")
    def test_ollama_is_selected_from_environment(self, chat_ollama):
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "ollama",
                "OLLAMA_MODEL": "qwen3.5:4b",
                "OLLAMA_BASE_URL": "http://localhost:11434",
            },
            clear=True,
        ):
            result = get_llm(temperature=0.4)

        chat_ollama.assert_called_once_with(
            model="qwen3.5:4b",
            base_url="http://localhost:11434",
            temperature=0.4,
            num_predict=512,
            reasoning=False,
        )
        self.assertIs(result, chat_ollama.return_value)


if __name__ == "__main__":
    unittest.main()
