# StudyBuddy — Day 2

## Run locally

1. Create and activate a virtual environment:
   - Windows: `python -m venv .venv` then `.venv\\Scripts\\activate`
   - macOS/Linux: `python -m venv .venv` then `source .venv/bin/activate`

2. Install dependencies:
   `pip install -r requirements.txt`

3. Copy `.env.example` to `.env` and add your Groq API key. Groq is the
   default provider. To use OpenAI, also add `OPENAI_API_KEY`; model names are
   optional and have defaults in `studybuddy/llm.py`. The current Groq default
   is `openai/gpt-oss-20b`; override it with an account-available model if needed.

4. Run the six-case experiment (three prompts x temperatures 0 and 1) with
   Groq:
   `python test_llm.py`

   Select OpenAI:
   `python test_llm.py --provider openai`

   Run all twelve cases with both providers (requires both API keys):
   `python test_llm.py --provider both`

Edit `SYSTEM_PROMPTS` in `studybuddy/prompts.py` to experiment with prompt
wording. Temperature changes response variability, not factual accuracy.
Never commit `.env` or share your API keys. If a configured model is no longer
available to your account, set the corresponding `GROQ_MODEL` or `OPENAI_MODEL`
in `.env` to an available model.
