
import pytest
from pydantic import ValidationError
from langchain_core.runnables import RunnableLambda

from studybuddy.chains import make_flashcards, make_quiz
from studybuddy.schemas import (
    Flashcard,
    FlashcardSet,
    QuizQuestion,
    QuizSet,
)


def test_flashcard_set_requires_five_cards():

    cards = [
        Flashcard(question=f"Q{i}", answer=f"A{i}")
        for i in range(5)
    ]

    result = FlashcardSet(flashcards=cards)

    assert len(result.flashcards) == 5


def test_quiz_accepts_valid_correct_index():

    question = QuizQuestion(
        question="What is an AI agent?",
        options=["A", "B", "C", "D"],
        correct_index=1,
        explanation="B is correct."
    )

    assert question.correct_index == 1


def test_quiz_rejects_invalid_index():

    with pytest.raises(ValidationError):

        QuizQuestion(
            question="Test question?",
            options=["A", "B", "C", "D"],
            correct_index=4,
            explanation="Test"
        )


def test_quiz_set_requires_three_questions():

    question = QuizQuestion(
        question="Test?",
        options=["A", "B", "C", "D"],
        correct_index=0,
        explanation="A is correct."
    )

    result = QuizSet(questions=[question, question, question])

    assert len(result.questions) == 3


def test_flashcard_set_rejects_wrong_card_count():
    cards = [
        Flashcard(question=f"Q{i}", answer=f"A{i}")
        for i in range(4)
    ]

    with pytest.raises(ValidationError):
        FlashcardSet(flashcards=cards)


def test_quiz_set_rejects_wrong_question_count():
    question = QuizQuestion(
        question="Test?",
        options=["A", "B", "C", "D"],
        correct_index=0,
        explanation="A is correct.",
    )

    with pytest.raises(ValidationError):
        QuizSet(questions=[question, question])


def test_quiz_rejects_wrong_option_count():
    with pytest.raises(ValidationError):
        QuizQuestion(
            question="Test?",
            options=["A", "B", "C"],
            correct_index=0,
            explanation="A is correct.",
        )


class StructuredOutputFake:
    def __init__(self, result):
        self.result = result

    def with_structured_output(self, schema):
        assert schema in (FlashcardSet, QuizSet)
        return RunnableLambda(lambda _: self.result)


def test_make_flashcards_returns_valid_structured_output():
    result = make_flashcards(
        "Embeddings",
        llm=StructuredOutputFake({
            "flashcards": [
                {"question": f"Q{i}", "answer": f"A{i}"}
                for i in range(5)
            ]
        }),
    )

    assert isinstance(result, FlashcardSet)
    assert len(result.flashcards) == 5


def test_make_quiz_returns_valid_structured_output():
    question = {
        "question": "Test?",
        "options": ["A", "B", "C", "D"],
        "correct_index": 2,
        "explanation": "C is correct.",
    }
    result = make_quiz(
        "AI",
        llm=StructuredOutputFake({"questions": [question, question, question]}),
    )

    assert isinstance(result, QuizSet)
    assert len(result.questions) == 3
