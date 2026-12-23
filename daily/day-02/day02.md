# Day 2 — Make Your First LLM Call

## Setup
- [x] `.venv` is available and selected for the project
- [x] Packages from `requirements.txt` are importable in `.venv`
- [x] Added `GROQ_API_KEY` to local `.env`
- [x] Confirmed `.env` is listed in `.gitignore`

## First LLM call
- Ran `python daily/day-02/test_llm.py` against Groq on 2026-12-22.
- Model: `openai/gpt-oss-20b`.
- Question used for every case: `What is an AI Agent?`
- Each response is capped at 512 tokens; excerpts below capture the observed
  difference without storing the full lengthy answers.

## System message experiment
| System message | What changed in the response? |
|---|---|
| Patient teacher | The answer used simple language and a supportive, step-by-step explanation. |
| Strict examiner | The answer focused on a concise, technically precise definition and components. |
| Cricket friend | The answer explained the agent through cricket roles and match situations. |

## Temperature experiment
| System message | Temperature 0 response excerpt | Temperature 1 response excerpt | Observed difference |
|---|---|---|---|
| Patient teacher | “Think of an AI Agent as a tiny, smart helper that can see, think, and act on its own.” | “Think of an AI agent as a tiny helper that can observe its surroundings, make decisions, and act on the world—all by itself.” | Both were beginner-friendly; the wording and examples changed, while the step-by-step teaching style remained. |
| Strict examiner | “An AI agent is a software (or hardware-software) system that perceives its environment, processes that perception, and takes actions to achieve specified goals.” | “An AI agent is a software entity that perceives its environment (via sensors or data inputs), reasons or learns from that perception, and takes actions [...] to achieve one or more goals.” | Temperature 0 used a definition plus tables; temperature 1 used a more compact component list. Both stayed technical. |
| Cricket friend | “Think of it as a cricket-fielding robot that can decide what to do on its own.” | “Think of an AI Agent as a cricket coach in a digital stadium.” | The cricket analogy changed from a robot fielder to a coach directing a team; temperature 1's answer was more narrative. |

These are observed differences from one run per setting, not guarantees that
temperature 0 is identical every time or temperature 1 is always more creative.
Temperature affects sampling variability, not factual accuracy.

## Key learnings
1. A virtual environment keeps this project's Python packages isolated.
2. LangChain's chat model accepts system and human messages through `invoke`.
3. Keep `GROQ_API_KEY` in the ignored `.env` file; never commit it.
4. The system message guides the response style; the human message supplies the request.
5. Temperature controls response variability, not factual accuracy.

## Issues and fixes
- The previous default Groq model returned a 404 for this account. Changed the
  default to the account-available `openai/gpt-oss-20b`.
- Windows' default console encoding could not print a Unicode character in the
  response. The experiment now configures UTF-8 output.
