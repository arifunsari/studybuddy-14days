# StudyBuddy AI v0.1

StudyBuddy AI is a personal learning assistant for AI and machine learning.
The v0.1 Streamlit app brings the reusable Day 5 and Day 6 capabilities into
one clean interface with a white, light-gray, and green visual theme.

## Features

- **Chat:** friendly, encouraging conversations with bounded session history.
- **Explain:** a beginner-friendly topic explanation distilled into three
  concise revision points by the existing study chain.
- **Flashcards:** five structured question and answer cards, revealed on demand.
- **Summarise My Notes:** select project PDFs/TXT files, upload PDF/TXT/CSV files
  (including multiple files), or enter a webpage URL; choose Auto, Stuff, or
  Map-Reduce summaries with source metadata displayed.
- **Provider configuration:** uses the existing Groq, OpenAI, NVIDIA, or
  Ollama settings from the project `.env` file.
- **Model switching:** choose a configured provider and model in the sidebar; the
  current selection is applied to Chat, Explain, Flashcards, and summarisation.
- **Session token budget:** set `STUDYBUDDY_TOKEN_BUDGET` to enforce a per-session
  request budget. Provider-reported token usage is counted when available; otherwise
  conservative request reservations are labeled as estimates.
- **Knowledge-base preparation:** split loaded documents with metadata intact and
  create local Sentence Transformers embeddings for semantic similarity experiments.

## Screenshots

No application screenshot is included yet. Add a captured screenshot here when
one is available, for example `docs/images/studybuddy-home.png`.

Day 8 document summary screenshot placeholder: add a captured image at
`docs/images/studybuddy-document-summary.png` when available.

## Installation and configuration

Use Python 3.10 or newer, then install the project dependencies:

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `LLM_PROVIDER` to `groq`, `openai`,
`nvidia`, or `ollama`. Add the matching API key for hosted providers. Ollama
must be running locally with the configured model available. Credentials stay
in the ignored `.env` file and are not shown in the interface. Set
`STUDYBUDDY_TOKEN_BUDGET` to a positive integer (default `100000`) to configure
the session usage budget. This budget resets with a new Streamlit session and
does not represent provider account credits or API quota.
`STUDYBUDDY_CONTEXT_WINDOW_TOKENS` sets the conservative context budget used by
Auto and Stuff summarisation (default `4096`). Auto estimates source tokens and
prompt/output room; if the source will not fit, it selects Map-Reduce. This is a
conservative character-based estimate because provider tokenizers and context
limits differ.

The OpenAI model picker offers `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.2-sol`, and
`gpt-6.3-astra`. The existing ChatOpenAI adapter routes these models through the
Responses API with a supported low reasoning effort and leaves temperature unset.
`gpt-6-luna` is the default when `OPENAI_MODEL` is empty or unset.
Groq and NVIDIA choices come from their configured model variables. Ollama
choices are read from the configured local server's installed model list.
Providers may still reject a model the account or local service cannot access;
the app reports authentication, quota, rate limit, access, model, timeout, and
connectivity failures without showing credentials.

Start the app from the repository root:

```bash
streamlit run app.py
```

## Technology stack

Python, Streamlit, LangChain, Pydantic, Sentence Transformers, NumPy,
python-dotenv, and the configured Groq, OpenAI, NVIDIA API Catalog, or Ollama chat model.

---

# 📚 StudyBuddy AI – 14 Days Challenge

An AI-powered learning assistant built during the **14 Days AI Agents Challenge**.

The goal of this project is to build an intelligent study companion that helps students learn AI and Machine Learning concepts through simple explanations, document-based question answering, quizzes, flashcards, and personalized learning experiences.

---

# 👨‍💻 About Me

**Name:** Arif Ansari  
**Location:** Hyderabad, India  
**Role:** AI Engineer

I am passionate about Artificial Intelligence, Machine Learning, Generative AI, Agentic AI, and building real-world AI applications. This repository documents my journey of building an AI-powered StudyBuddy from scratch over 14 days.

---

# 🚀 Project Goal

StudyBuddy AI aims to become an intelligent learning assistant that can:

- 📖 Explain AI and Machine Learning concepts
- 💬 Answer questions from study documents
- 📝 Generate quizzes and flashcards
- 📚 Summarize learning material
- 🎯 Provide real-world examples
- 🤖 Act as a personalized AI study companion

---

# 📚 Selected Topic

**AI & Machine Learning Fundamentals**

The knowledge base includes topics such as:

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Generative AI
- Agentic AI
- Large Language Models (LLMs)
- Prompt Engineering
- Retrieval-Augmented Generation (RAG)

---

# 🛠️ Tech Stack

- Python
- Git & GitHub
- LangChain
- LangGraph
- NVIDIA API Catalog, Groq / OpenAI APIs, Ollama
- ChromaDB / FAISS
- Streamlit

---

# 📂 Project Structure

```text
studybuddy-14days/
│
├── README.md
├── requirements.txt
├── .env.example
├── studybuddy/
│   ├── llm.py
│   ├── prompts.py
│   └── chains.py
├── daily/
│   ├── day-01/
│   │   └── day01.md
│   ├── day-02/
│   │   ├── day02.md
│   │   ├── day02-follow-along.md
│   │   └── test_llm.py
│   ├── day-03/
│   │   ├── day03.md
│   │   └── compare.py
│   ├── day-04/
│   │   ├── day04.md
│   │   └── day04.py
│   └── day-05/ ... day-14/
│
├── data/
│   ├── AI_Basics.pdf
│   ├── Machine_Learning.pdf
│   └── ...
├── tests/
│   ├── test_llm_config.py
│   └── test_chains.py
│
└── .gitignore
```

---

# 📅 Challenge Progress

| Day | Topic | Status |
|-----|-------------------------------|--------|
| Day 01 | [AI Agent Fundamentals](daily/day-01/day01.md) | ✅ Completed |
| Day 02 | [First LLM Call](daily/day-02/day02.md) | ✅ Completed |
| Day 03 | [Open vs. Closed Models](daily/day-03/day03.md) | ✅ Completed |
| Day 04 | [Prompt Templates and Your First Chain](daily/day-04/day04.md) | ✅ Demo run; review outputs |
| Day 05 | [Structured Output: Flashcards and Quizzes](daily/day-05/day05.md) | ✅ Implemented and tested |
| Day 06 | [A Chatbot That Remembers](daily/day06.md) | ✅ Completed |
| Day 07 | Coming Soon | ⏳ |
| Day 08 | [Load Your Documents and Summarise Them](daily/day-08/day08.md) | Completed |
| Day 09 | [Text Splitting and Embeddings](daily/day09.md) | Completed |
| Day 10–14 | AI Agent Development | ⏳ |

---

## Daily LinkedIn post checklist

Include the day and topic, one thing learned, one thing built (a screenshot
helps), and the repository link. Tag Indian Data Club first, then Codebasics,
and include `#14DaysOfAIAgents`.

---

# 🎯 Learning Journey

This repository tracks my progress through the **14 Days AI Challenge**. Every day I will add new concepts, experiments, and project updates while building StudyBuddy AI into a complete AI-powered learning assistant.

---

# ⭐ Connect With Me

**GitHub:** https://github.com/arifunsari/studybuddy-14days

**LinkedIn:** https://linkedin.com/in/YOUR_PROFILE
