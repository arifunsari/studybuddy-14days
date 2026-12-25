
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Flashcard(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, description="Flashcard question")
    answer: str = Field(min_length=1, description="Correct answer")


class FlashcardSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flashcards: list[Flashcard] = Field(
        min_length=5,
        max_length=5,
        description="Exactly five flashcards",
    )


class QuizQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, description="Quiz question")
    options: list[Annotated[str, Field(min_length=1)]] = Field(
        min_length=4,
        max_length=4,
        description="Exactly four answer options",
    )
    correct_index: int = Field(
        ge=0,
        le=3,
        description="Index of correct option, from 0 to 3",
    )
    explanation: str = Field(
        min_length=1,
        description="Why this answer is correct",
    )


class QuizSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[QuizQuestion] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three quiz questions",
    )
