# Day 2 — Make Your First LLM Call

## Setup
- [x] `.venv` is available and selected for the project
- [x] Packages from `requirements.txt` are importable in `.venv`
- [x] Added `GROQ_API_KEY` to local `.env`
- [x] Confirmed `.env` is listed in `.gitignore`

## First LLM call
- Run `python test_llm.py` to make the live Groq calls.
- Model configured: `llama-3.3-70b-versatile` (override with `GROQ_MODEL` if needed).
- Live response: Not recorded here; run the script to capture your own reply.

## System message experiment
| System message | What changed in the response? |
|---|---|
| Patient teacher | Note how the explanation is simplified and encouraging. |
| Strict examiner | Note differences in precision, directness, and tone. |
| Cricket friend | Note the cricket analogy used to explain the concept. |

## Temperature experiment
| Temperature | What changed? |
|---|---|
| 0 | Usually produces a more consistent, focused answer. |
| 1 | Allows more variation and creativity; compare the actual wording. |

Temperature changes the sampling behavior, so these are tendencies rather than
guarantees. Your exact replies can differ between runs.

## Key learnings
1. A virtual environment keeps this project's Python packages isolated.
2. LangChain's chat model accepts system and human messages through `invoke`.
3. Keep `GROQ_API_KEY` in the ignored `.env` file; never commit it.
4. The system message guides the response style; the human message supplies the request.
5. Temperature controls response variability, not factual accuracy.

## Issues and fixes
- The pre-existing `.venv` has no `pip` module, but Pylance confirmed the
  required packages are importable; no reinstall was needed.
