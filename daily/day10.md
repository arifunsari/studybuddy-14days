# Day 10 – Vector Stores and Retrievers

## Objective

Extend StudyBuddy's document-loading, chunking, and local embedding pipeline with a **persistent Chroma vector database** and a configurable **LangChain retriever** supporting both standard similarity search and Maximum Marginal Relevance (MMR).

## What I learned

- **Vector stores:** Databases optimized for storing embedding vectors alongside original text and metadata (`source`, `page`) so semantically similar chunks can be queried quickly.
- **Chroma:** A lightweight, local-first vector database that integrates directly with LangChain via `langchain-chroma`.
- **Persistent storage:** Saving the Chroma collection to `./chroma_db` keeps embeddings on disk across Python runs, avoiding repeated embedding computation and duplicate documents.
- **Semantic search:** Queries are embedded with the same model (`sentence-transformers/all-MiniLM-L6-v2`) and compared against stored chunk vectors in embedding space instead of relying only on exact keyword overlap.
- **Retrievers:** LangChain's `vector_store.as_retriever(...)` exposes a uniform `.invoke(question)` interface that plugs directly into downstream RAG chains.
- **Similarity search:** Returns the top `k` nearest chunks to the query vector, which can include duplicate or near-duplicate slides/chunks.
- **MMR (Maximum Marginal Relevance):** Fetches a larger candidate pool (`fetch_k`) and selects `k` results that balance query relevance with diversity (`lambda_mult`), reducing repetitive results.

## Implementation details

Extended `studybuddy/kb.py` while reusing all existing Day 8 and Day 9 helpers (`load_all`, `split_docs`, `get_embeddings`):

- **Defaults:**
  - `DEFAULT_DATA_FOLDER = "data"`
  - `DEFAULT_PERSIST_DIRECTORY = "./chroma_db"`
  - `DEFAULT_COLLECTION_NAME = "studybuddy"`
  - `DEFAULT_INDEX_CHUNK_SIZE = 600` (selected from Day 9 token-limit check to avoid truncating past 256 tokens)
  - `DEFAULT_INDEX_CHUNK_OVERLAP = 120`
  - `DEFAULT_MMR_FETCH_K = 20`
  - `DEFAULT_MMR_LAMBDA_MULT = 0.5`
- **`_make_chroma_store(...)`:** Opens or creates the persistent `Chroma` store in `./chroma_db` for collection `studybuddy`, using `get_embeddings()`.
- **`build_index(...)`:**
  1. Opens the persistent Chroma collection.
  2. Checks `vector_store._collection.count()`. If `> 0`, immediately returns the existing store without re-loading or duplicating chunks.
  3. Otherwise runs `load_all("data")`, splits with `split_docs(documents, chunk_size=600, chunk_overlap=120)`, and indexes via `vector_store.add_documents(chunks)`, preserving `source` and `page` metadata.
- **`get_retriever(k=4, search_type="similarity", ...)`:**
  - Validates `k`, `search_type` (`"similarity"` or `"mmr"`), `fetch_k >= k`, and `0.0 <= lambda_mult <= 1.0`.
  - Returns `vector_store.as_retriever(search_type=..., search_kwargs=...)`.
- **Caching alignment:** Aligned `get_embeddings()` in `studybuddy/kb.py` with the `_load_embeddings` wrapper already present in root `kb.py` and expected by `tests/test_kb.py` (so failed model loads are not cached).

### How the indexing pipeline works

```text
data/ (.pdf, .txt)
  -> load_all("data")          [studybuddy/loaders.py]
  -> split_docs(600, 120)      [studybuddy/kb.py]
  -> get_embeddings()          [all-MiniLM-L6-v2, CPU, normalized]
  -> Chroma("./chroma_db", collection="studybuddy")
  -> get_retriever(k, search_type="similarity" | "mmr")
```

## Files created and modified

- **Modified:**
  - `studybuddy/kb.py` – added `build_index()`, `get_retriever()`, `_make_chroma_store()`, and aligned `_load_embeddings`.
  - `requirements.txt` – added `langchain-chroma`.
  - `.gitignore` – added `chroma_db/`.
  - `tests/test_kb.py` – added unit tests for `build_index()`, `get_retriever()` (similarity & MMR), and argument validation.
- **Created:**
  - `daily/day-10/run_experiments.py` – runnable script executing Tests 1–5 against the real `data/` documents.
  - `daily/day10.md` – this Day 10 documentation file.

## Integration note

Inspection of `studybuddy/chains.py`, `studybuddy/chat.py`, and `app.py` confirmed that StudyBuddy currently implements Chat, Explain, Flashcards, Quiz, and Summarise My Notes (Stuff/Map-Reduce), with **no existing RAG/QA pipeline**. Per the modularity goal, `build_index()` and `get_retriever()` are kept cleanly in `studybuddy/kb.py` without modifying `app.py`, ready to be plugged into a future RAG chain (e.g., `retriever | format_docs | prompt | get_llm()`).

## Actual test results

Environment: `.venv` (Python 3.13.5) with `langchain-chroma==1.2.0`, `chromadb==1.5.9`, `langchain-huggingface==1.3.0`, `sentence-transformers==6.3.0`.

### Test 1 & Test 2: Index Creation & Persistence

```text
Collection: studybuddy
Persist directory: ./chroma_db
Chunk count after first build_index(): 70
Persist directory exists: True

Chunk count after second build_index(): 70
Duplicates added: 0
```

Confirmed across **separate Python processes**: re-running `daily/day-10/run_experiments.py` reused the existing 70 chunks with `0` duplicates added.

### Corpus check (`data/`)

| File | Total docs | Non-empty docs | Empty docs |
|---|---:|---:|---:|
| `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` | 61 | 60 | 1 |
| `Generative-AI-Study-Notes-arif-ansari-ai (3).pdf` | 15 | 0 | 15 |
| `linear_regression_notes.txt` | 1 | 1 | 0 |
| `linear_regression_quick_guide.pdf` | 1 | 1 | 0 |
| **Total** | **78** | **62** | **16** |

> **Important finding:** All 15 pages of `Generative-AI-Study-Notes-arif-ansari-ai (3).pdf` returned **no extractable text** with `PyPDFLoader` (likely image-based slides). Because of this, topics like LLMs, embeddings, AI agent tool use, RAG, and vector databases are **not present** in the indexed text.

### Test 3A: Original 5 Semantic Search Questions (`k=4`, `similarity`)

| # | Question | Top retrieved result | Source / Page | Relevant? |
|---|---|---|---|---|
| Q1 | How are LLMs trained? | `@glaforge How Google does Machine Learning https://www.coursera.org/ learn/google-machine-learning` | `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` / `59` | No (topic not in indexed text; partial ML training context at `[3]` `linear_regression_quick_guide.pdf` p.0 & `[4]` Cloud ML Engine p.53) |
| Q2 | What is the role of embeddings in semantic search? | `Natural Language API Extract entities, sentiment, and syntax from text` | `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` / `29` | No (topic not in indexed text) |
| Q3 | How do AI agents use tools? | `@glaforge How did we escape the AI winter? ...` | `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` / `2` | No (topic not in indexed text; `[3]` lists Google ML tools p.16) |
| Q4 | What is retrieval-augmented generation (RAG)? | `@glaforge Web annotations "fullMatchingImages": ...` | `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` / `22` | No (topic not in indexed text) |
| Q5 | How does a vector database retrieve relevant information? | `Machine learning is learning from examples and experience` | `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` / `8` | No (topic not in indexed text) |

**Accuracy on original 5 questions: 0/5** — honestly expected because none of those 5 concepts appear in the extractable text of the current `data/` files.

### Test 3B: Corpus-Adapted 5 Semantic Search Questions (`k=4`, `similarity`)

To verify the retriever's true semantic search accuracy against content that actually exists in `data/`:

1. **C1: How does linear regression make predictions and measure error?**
   - `[1]` `linear_regression_notes.txt` | page=`N/A` — *"Linear Regression: Quick Study Notes Linear regression is a supervised learning method for predicting a numeric label from one or more input features. A simple model can be written as y_hat = b + w*x..."*
   - `[2]` `linear_regression_quick_guide.pdf` | page=`0` — *"Linear Regression: Quick Study Guide Supervised learning uses examples with known labels... A loss function measures error between predictions and labels..."*
   - **Relevant? Yes** (both `[1]` and `[2]` directly answer the question).
2. **C2: What Google Cloud API extracts entities, sentiment, and syntax from text?**
   - `[1]` `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` | page=`29` — *"Natural Language API Extract entities, sentiment, and syntax from text"*
   - **Relevant? Yes** (exact answer at rank 1).
3. **C3: How does Airbnb use the Translation API?**
   - `[1]` `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` | page=`27` — *"— connecting guests through translation ● 60% of Airbnb bookings connect people who use the app in different languages ● Using the Translation API to translate listings, reviews, and conversations significantly improves a guest’s likelihood to book"*
   - **Relevant? Yes** (exact answer at rank 1).
4. **C4: What is AutoML and what can you do with it?**
   - `[1]` `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` | page=`55` — *"AutoML [ALPHA] Fine-tune pre-trained models with your own datasets"*
   - **Relevant? Yes** (exact answer at rank 1).
5. **C5: How can you build chatbots and conversational interfaces on Google Cloud?**
   - `[1]` `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` | page=`41` — *"@glaforge Build chatbots and conversational interfaces"*
   - `[2]` `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` | page=`42` — *"@glaforge Build chatbots and conversational interfaces"*
   - `[3]` `Machine_Intelligence_at_Google_Scale_Guillaume_Laforge.pdf` | page=`0` — *"Machine Intelligence at Google Scale Vision, Video, NLP, Speech, TTS, Dialogflow TensorFlow, Cloud ML Engine, AutoML..."*
   - **Relevant? Yes** (directly matches Dialogflow/chatbots slides; also highlights duplicate slide text across pages 41 and 42).

**Accuracy on corpus-adapted 5 questions: 5/5 (100% at rank 1).**

### Test 4: `k=2` vs `k=6`

Question: `"What Machine Learning tools and APIs does Google offer?"`

- **`k=2`:** Returned page `16` (full list of Google ML APIs/tools) and page `59` (Coursera link). Concise, low token usage, but omits TensorFlow details and the ML spectrum overview.
- **`k=6`:** Returned pages `16`, `59`, `50` (TensorFlow details: Python/C++, CNNs, RNNs, LSTMs), `4` (*"Machine Learning is everywhere at Google"*), `5` (*"Machine Learning is everywhere at Google"* — **duplicate**), and `7` (*"The Machine Learning Spectrum"*). More context, but higher token cost and introduces a duplicate slide and low-signal pages.

### Test 5: Similarity Search vs MMR (`k=4`)

Question: `"What Machine Learning tools and APIs does Google offer?"`

| Rank | `similarity` | `mmr` (`fetch_k=20`, `lambda_mult=0.5`) |
|---:|---|---|
| 1 | `p.16` – Machine Learning tools by Google at your disposal | `p.16` – Machine Learning tools by Google at your disposal |
| 2 | `p.59` – How Google does Machine Learning (Coursera link) | `p.59` – How Google does Machine Learning (Coursera link) |
| 3 | `p.50` – TensorFlow overview (APIs, neural networks) | `p.50` – TensorFlow overview (APIs, neural networks) |
| 4 | `p.4` – `"Machine Learning is everywhere at Google"` (generic slide) | `p.7` – `"The Machine Learning Spectrum"` (APIs, MLaaS, custom models) |

**Finding:** MMR preserved the top 3 relevant results and replaced the generic, repetitive slide on page 4 with the more diverse and informative slide on page 7.

## Challenges faced and solutions

1. **Missing dependencies in `.venv`:** `langchain-huggingface`, `sentence-transformers`, and `langchain-chroma` were not yet installed in `.venv`. Installed via `python -m pip install -r requirements.txt` after adding `langchain-chroma`.
2. **Stale `studybuddy/kb.py` vs root `kb.py`:** `tests/test_kb.py` expected `studybuddy.kb._load_embeddings` (which existed in root `kb.py` but not `studybuddy/kb.py`). Aligned `studybuddy/kb.py` so all unit tests pass.
3. **Unextractable text in `Generative-AI-Study-Notes-arif-ansari-ai (3).pdf`:** `PyPDFLoader` extracted 0 characters from all 15 pages, explaining why GenAI/RAG/LLM questions could not match anything in Chroma. Documented honestly and verified retrieval accuracy with 5 corpus-aligned questions.
4. **Hugging Face revision lookup warning:** In the offline sandbox, `sentence-transformers` logged a 403 warning when checking model revision metadata, then loaded cleanly from the local cache.

## Commands to run

```bash
# Install dependencies (including langchain-chroma)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run unit tests
.\.venv\Scripts\python.exe -m pytest -q

# Run Day 10 indexing, persistence, and retrieval experiments
.\.venv\Scripts\python.exe daily/day-10/run_experiments.py
```

## Day 10 learning summary

StudyBuddy now has a working, persistent, duplicate-safe Chroma vector store (`./chroma_db`, collection `studybuddy`) and a configurable LangChain retriever supporting both similarity search and MMR. All 82 unit tests pass, persistence across runs is verified (`70` chunks, `0` duplicates), semantic search achieves **5/5** accuracy on topics present in `data/`, and MMR demonstrably improves result diversity over pure similarity search. Adding OCR or text-based GenAI/RAG notes to `data/` will be the highest-leverage next step before wiring this retriever into a full RAG Q&A chain.
