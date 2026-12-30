# Day 11 – Build a RAG Chatbot with Sources (StudyBuddy v0.2)

## Objective

Upgrade StudyBuddy to **StudyBuddy v0.2** by connecting the Day 8 document loader, Day 9 embeddings, Day 10 persistent Chroma vector store/retriever, and the existing LLM adapter into a complete **Retrieval-Augmented Generation (RAG)** chatbot with verifiable source filenames and page citations.

## What I learned

- **Closed-book vs. open-book LLMs:** A closed-book LLM answers purely from its pre-training weights, which can go stale or miss private study notes. An open-book (RAG) LLM reads retrieved passages at query time and grounds its answer in those exact documents.
- **Retrieve → Augment → Generate:**
  1. **Retrieve** the top `k` semantically relevant chunks from Chroma (`get_retriever()`).
  2. **Augment** the prompt by formatting those chunks with `[Source: filename | Page: number]` headers (`format_docs()`).
  3. **Generate** a grounded answer using the existing LLM (`get_llm()` / `get_cached_llm()`).
- **Grounding & hallucination prevention:** Setting `temperature=0.0` and instructing the model to reply with the exact phrase `"I don't know from these notes."` whenever the context does not support the answer prevents outside-knowledge fabrication.
- **Source attribution:** Extracting `source` and `page` metadata directly from the exact `retrieved_docs` passed to the LLM guarantees that every citation displayed in the UI matches real indexed chunks—never invented by the model.

## RAG Architecture

```mermaid
flowchart LR
    U["User Question"] --> R["Chroma Retriever<br/>(studybuddy/kb.py)"]
    DB[("Persistent ChromaDB<br/>./chroma_db")] --> R
    R --> D["Retrieved Chunks<br/>(source + page metadata)"]
    D --> F["format_docs()<br/>[Source: file | Page: N]"]
    D --> S["extract_sources()<br/>(deduplicated citations)"]
    F --> P["RAG_PROMPT<br/>(grounded system rules)"]
    U --> P
    P --> L["Existing LLM<br/>(studybuddy/llm.py)"]
    L --> O["StrOutputParser()"]
    O --> A["Grounded Answer"]
    S --> UI["Streamlit: Ask My Notes<br/>(Sources Used expander)"]
    A --> UI
```

## Implementation details

### `studybuddy/rag.py`

Reuses `get_retriever()` from `studybuddy/kb.py` and `get_llm()` from `studybuddy/llm.py` with zero duplicate vector databases or LLM adapters:

- **`ABSTENTION_TEXT`:** `"I don't know from these notes."`
- **`format_docs(docs)`:** Formats each non-empty chunk as `[Source: <filename> | Page: <page>]\n\n<content>`, safely falling back to `unknown` and `N/A` when metadata is missing.
- **`extract_sources(docs)`:** Returns deduplicated `{"source": filename, "page": page}` dictionaries while preserving retrieval order.
- **`RAG_PROMPT`:** `ChatPromptTemplate` enforcing strict context-only answering, exact abstention phrasing, beginner-friendly tone, and accurate source/page citations.
- **`build_rag_chain(...)` & `rag_chain`:** LCEL pipeline (`{"context": retriever | format_docs, "question": RunnablePassthrough()} | RAG_PROMPT | model | StrOutputParser()`). `rag_chain` wraps construction lazily so importing `studybuddy.rag` causes no import-time I/O while supporting `rag_chain.invoke("Your question here")`.
- **`ask_question(question, ...)`:** Validates empty questions, verifies `./chroma_db` exists, retrieves documents once, invokes the grounded chain with those exact docs, and returns `{"answer", "sources", "retrieved_docs"}`. Raises `RAGError` for missing/unreadable vector stores.

### Streamlit UI upgrade (`app.py` → StudyBuddy v0.2)

- Added **"Ask My Notes"** (`📚  Ask My Notes`) to the existing sidebar `st.radio` study modes.
- Preserved all existing modes (`Chat`, `Explain`, `Flashcards`, `Summarise My Notes`), theme colors, section headers, provider/model picker, and session token budget tracking.
- Stores Q&A history in `st.session_state.rag_history` (cleared by **Clear Conversation**).
- Displays each answer in `st.chat_message` with a collapsible **`Sources Used`** `st.expander()` listing each source filename and page number.
- Handles empty questions, missing vector store (`RAGError`), and LLM provider errors (`provider_error_message`) cleanly without exposing raw tracebacks.

## Live test results

Command: `.\.venv\Scripts\python.exe daily/day-11/run_experiments.py --provider groq` (`temperature=0.0`, `k=4`, `search_type="similarity"`, wall time **19s**).

*(Note: Local Ollama `qwen3.5:4b` was tested first but its `llama-server` process crashed with `GGML_ASSERT(sched->context_buffer != NULL)` on this machine; Groq was used via the new `--provider` flag.)*

### Test 1: Five Answerable Questions

| # | Question | Grounded Answer (summary/actual) | Cited Source & Page | Metadata Valid | Pass/Fail |
|---|---|---|---|---|---|
| A1 | How does linear regression predict a numeric label and what is the one-feature formula? | Weighted sum of input features plus bias term; $\hat{y} = b + w \times x$. | `linear_regression_quick_guide.pdf` (`Page: 0`), `linear_regression_notes.txt` (`Page: N/A`) | `True` | **PASS** |
| A2 | What does the Google Natural Language API extract from text? | Entities, sentiment, and syntax from text. | `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` (`Page: 29`) | `True` | **PASS** |
| A3 | How does Airbnb use the Translation API? | Translates listings, reviews, and conversations between guests and hosts to connect people across languages and improve booking likelihood. | `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` (`Page: 27`) | `True` | **PASS** |
| A4 | What is AutoML according to the slides? | A Google Cloud service that lets you fine-tune pre-trained models with your own datasets. | `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` (`Page: 55`) | `True` | **PASS** |
| A5 | What deep learning library did Google create and what programming languages does it provide APIs in? | TensorFlow; Python and C++ (experimental Java and Go). | `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` (`Page: 50`) | `True` | **PASS** |

**Answerable grounding accuracy: 5/5 (100%).**

### Test 2: Two Unanswerable Questions

| # | Question | Actual Answer | Abstained Correctly? | Metadata Valid | Pass/Fail |
|---|---|---|---|---|---|
| U1 | What is the capital city of Australia? | `I don't know from these notes.` | `True` | `True` | **PASS** |
| U2 | How does photosynthesis work in green plants? | `I don't know from these notes.` | `True` | `True` | **PASS** |

**Unanswerable abstention accuracy: 2/2 (100%).**

### Test 3 & Test 4: Source Verification & Error Handling

- **Source verification:** `SOURCE_METADATA_VALID: True` on all 7 live queries (every cited filename exists in `data/` and every page matches retrieved chunk metadata; missing PDF page for `.txt` is represented honestly as `N/A`).
- **Empty question:** `PASS` (`Please enter a question before asking StudyBuddy.`)
- **Missing vector store:** `PASS` (`The StudyBuddy knowledge base index was not found. Run python daily/day-10/run_experiments.py (or build_index()) first.`)
- **Retrieval & LLM failure handling:** Verified in [tests/test_rag.py](file:///z:/14_day_Agentic_AI/studybuddy-14days/tests/test_rag.py).

### Test 5: Full Pytest Suite

```text
.\.venv\Scripts\python.exe -m pytest -q
93 passed, 1 warning in 14.22s
```

All Day 1–10 tests plus 11 new RAG & Streamlit `Ask My Notes` tests passed.

## Challenges faced and solutions

1. **Local Ollama crash (`GGML_ASSERT(sched->context_buffer != NULL)`):** Local `qwen3.5:4b` crashed during inference. Added `--provider` to `daily/day-11/run_experiments.py` and verified all live RAG tests against the configured Groq provider.
2. **Import-time safety for `rag_chain`:** Wrapped `rag_chain` in `_LazyRAGChain` so `from studybuddy.rag import rag_chain` works in tests and tooling even before `./chroma_db` or an API key is loaded, while still supporting `rag_chain.invoke("...")`.
3. **Unextractable PDF text (carried over from Day 10):** All 15 pages of `Generative-AI-Study-Notes-arif-ansari-ai (3).pdf` have no extractable text, so answerable evaluation questions were grounded in the extractable content of `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf`, `linear_regression_quick_guide.pdf`, and `linear_regression_notes.txt`.

## Files created and modified

- **Created:**
  - `studybuddy/rag.py`
  - `tests/test_rag.py`
  - `daily/day-11/run_experiments.py`
  - `daily/day11.md`
- **Modified:**
  - `app.py` (added `Ask My Notes` mode, updated version label to `v0.2`)
- **Dependencies:** No new packages added (`requirements.txt` already includes everything required).

## Commands to run StudyBuddy v0.2

```powershell
# Run full unit test suite (Days 1–11)
.\.venv\Scripts\python.exe -m pytest -q

# Run live RAG evaluation (choose groq, openai, nvidia, or ollama)
.\.venv\Scripts\python.exe daily/day-11/run_experiments.py --provider groq

# Start StudyBuddy v0.2 Streamlit app
.\.venv\Scripts\streamlit.exe run app.py
```

## Day 11 learning summary

StudyBuddy v0.2 now connects document loading, chunking, embeddings, ChromaDB, and LLMs into a grounded RAG chatbot with expandable source citations in Streamlit. Live evaluation achieved **5/5** grounded answerable responses, **2/2** exact abstentions on unanswerable questions, **7/7** verified source/page metadata checks, and **93/93** passing unit tests.
