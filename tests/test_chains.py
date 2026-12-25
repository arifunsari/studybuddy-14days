import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from studybuddy.chains import build_chains


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.model_calls = []

        def fake_model(prompt_value):
            messages = prompt_value.to_messages()
            system_message = messages[0].content
            human_message = messages[-1].content
            self.model_calls.append((system_message, human_message))

            if "helpful AI tutor" in system_message:
                topic = human_message[len("Explain ") :].rstrip(".")
                return AIMessage(content=f"Explanation of {topic}.")

            explanation = human_message.partition("Explanation:\n")[2]
            topic = explanation.replace("Explanation of ", "", 1).rstrip(".")
            return AIMessage(
                content=(
                    f"- Learn {topic}\n"
                    f"- Review {topic}\n"
                    f"- Practice {topic}"
                )
            )

        self.fake_llm = RunnableLambda(fake_model)
        self.explain_chain, self.study_chain = build_chains(self.fake_llm)

    def test_explain_chain_populates_prompt_and_returns_text(self):
        result = self.explain_chain.invoke(
            {"topic": "embeddings", "level": "school"}
        )

        self.assertIsInstance(result, str)
        self.assertEqual(result, "Explanation of embeddings.")
        system_message, human_message = self.model_calls[0]
        self.assertIn("school learner", system_message)
        self.assertEqual(human_message, "Explain embeddings.")

    def test_study_chain_uses_two_model_steps(self):
        result = self.study_chain.invoke(
            {"topic": "tokens", "level": "college"}
        )

        self.assertEqual(len(self.model_calls), 2)
        self.assertIn("helpful AI tutor", self.model_calls[0][0])
        self.assertIn("study assistant", self.model_calls[1][0])
        self.assertIn("Explanation of tokens.", self.model_calls[1][1])
        self.assertIsInstance(result, str)
        self.assertEqual(len(result.splitlines()), 3)

    def test_batch_returns_three_results_in_input_order(self):
        topics = [
            {"level": "college", "topic": "tokens"},
            {"level": "college", "topic": "temperature"},
            {"level": "college", "topic": "context window"},
        ]

        results = self.study_chain.batch(topics)

        self.assertEqual(len(results), 3)
        self.assertIn("Learn tokens", results[0])
        self.assertIn("Learn temperature", results[1])
        self.assertIn("Learn context window", results[2])

    def test_missing_prompt_variable_names_the_missing_input(self):
        with self.assertRaisesRegex(KeyError, "topic"):
            self.explain_chain.invoke({"level": "school"})

    @patch("studybuddy.chains.get_llm")
    def test_injected_model_avoids_initializing_a_provider(self, get_llm):
        build_chains(self.fake_llm)

        get_llm.assert_not_called()

    @patch("studybuddy.chains.get_llm")
    def test_default_model_is_initialized_once(self, get_llm):
        get_llm.return_value = self.fake_llm

        explain_chain, study_chain = build_chains()

        get_llm.assert_called_once_with()
        self.assertIsNotNone(explain_chain)
        self.assertIsNotNone(study_chain)


if __name__ == "__main__":
    unittest.main()
