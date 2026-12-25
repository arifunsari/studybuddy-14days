
# Day 5 — Structured Output

## What I learned
- Pydantic models can constrain AI responses into predictable data structures.
- LangChain `with_structured_output()` connects an LLM result to a Pydantic schema.
- Pydantic validates list sizes, field values, and required fields before application code uses them.
- Structured data keeps flashcard and quiz workflows type-safe and easy to test.

## What I built
- `Flashcard` and `FlashcardSet` models for exactly five flashcards.
- `QuizQuestion` and `QuizSet` models for exactly three questions with four options each.
- `make_flashcards(topic)` and `make_quiz(topic)` in `studybuddy/chains.py`.
- An interactive terminal quiz in `daily/day-05/quiz.py`.

## Implementation
The schemas use Pydantic `Field` constraints to require five flashcards, three
questions, exactly four options, and a correct index from 0 through 3.
The chain functions pass these schemas to `with_structured_output()` and
call `model_validate()` before returning the result.

## Testing
- Run the schema tests with `python -m pytest tests/test_schemas.py`.
- Run the complete suite with `python -m pytest`.
- Run syntax/import checks with `python -m compileall studybuddy daily tests`.
- Run the live quiz with `python daily/day-05/quiz.py "AI Agents"`.

## Observations
The model should always return exactly three questions because the Pydantic
`QuizSet` constraints validate the generated result. The quiz converts a
1-based terminal choice to the schema's 0-based `correct_index` and reports
the final score. Live output will vary depending on model provider and topic.

## Quiz Result
The live Ollama quiz returned a score of **1 / 3**. Piped answers were:
`1, 2, 3`; the second answer was correct.

## Model observation
The live quiz generated exactly three questions with four options each. The
answers and explanations were relevant to AI agents. A terminal encoding issue
with emoji status text was found and replaced with ASCII-safe output.

## Key takeaway
Structured output makes AI responses easier to validate, test, and integrate
into applications.
