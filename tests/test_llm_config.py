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

if __name__ == "__main__":
    unittest.main()
