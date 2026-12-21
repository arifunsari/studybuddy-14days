# StudyBuddy — Day 2

## Run locally

1. Create and activate a virtual environment:
   - Windows: `python -m venv .venv` then `.venv\\Scripts\\activate`
   - macOS/Linux: `python -m venv .venv` then `source .venv/bin/activate`

2. Install dependencies:
   `pip install -r requirements.txt`

3. Copy `.env.example` to `.env` and add your Groq API key.

4. Run:
   `python test_llm.py`

Never commit `.env` or share your API key. If the configured model is no longer available in your Groq account, replace `GROQ_MODEL` in `.env` with a currently supported model from the Groq model catalogue.
