# StudyBuddy — Day 2

## Run locally

1. Create and activate a virtual environment:
   - Windows: `python -m venv .venv` then `.venv\\Scripts\\activate`
   - macOS/Linux: `python -m venv .venv` then `source .venv/bin/activate`

2. Install dependencies:
   `pip install -r requirements.txt`

3. Copy `.env.example` to `.env`. Set `LLM_PROVIDER=groq` and add your Groq API
   key, or set `LLM_PROVIDER=ollama` to use your local Ollama model. To use the
   retained OpenAI integration, set `LLM_PROVIDER=openai` and add
   `OPENAI_API_KEY`. Provider-specific model names are optional.

4. Run the six-case experiment (three prompts x temperatures 0 and 1) with
   Groq:
   `python daily/day-02/test_llm.py`

   Override the environment provider for one run:
   `python daily/day-02/test_llm.py --provider openai`

   Run both Groq and OpenAI (requires both API keys):
   `python daily/day-02/test_llm.py --provider both`

Edit `SYSTEM_PROMPTS` in `studybuddy/prompts.py` to experiment with prompt
wording. Temperature changes response variability, not factual accuracy.
Never commit `.env` or share your API keys. If a configured model is no longer
available to your account, set the corresponding `GROQ_MODEL` or `OPENAI_MODEL`
in `.env` to an available model.
