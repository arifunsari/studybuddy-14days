# Day 3 — Compare Cloud and Local Models

## Setup

- Ollama is installed and responding locally.
- Pulled local model: `qwen3.5:4b` (about 3.3 GB).
- Comparison temperature: `0.3` for every model.
- Same question and the same three system prompts are used for each model.

Run the cloud comparison from the repository root:

```powershell
python daily/day-03/compare.py
```

The runner reports response time and answer text for each model/prompt pair.
To also try the local model (this may be slow on CPU), run:

```powershell
python daily/day-03/compare.py --include-local
```

To also compare the NVIDIA and OpenAI API models from `.env`, run:

```powershell
python daily/day-03/compare.py --include-local --include-cloud-extras
```

Use `--temperature 0` (or another value) to repeat the comparison at a different
temperature. Quality ratings below are provisional assistant ratings; review
the answers and adjust them to your own judgment.

## Results

| Model | Prompt | Latency (seconds) | Quality (1–5) | Notes |
|---|---|---:|---:|---|
| Groq large (`openai/gpt-oss-120b`) | Patient Teacher | 1.41 | 4 | Clear explanation; output was cut off at the 512-token limit. |
| Groq large (`openai/gpt-oss-120b`) | Strict Examiner | 1.19 | 4 | Detailed and technically focused; output was cut off. |
| Groq large (`openai/gpt-oss-120b`) | Cricket Friend | 1.26 | 4 | Good cricket analogy; output was cut off. |
| Groq small (`allam-2-7b`) | Patient Teacher | 0.69 | 3 | Understandable, but repetitive and generic. |
| Groq small (`allam-2-7b`) | Strict Examiner | 0.50 | 3 | Mostly correct, but broad and less precise. |
| Groq small (`allam-2-7b`) | Cricket Friend | 0.40 | 4 | Friendly cricket framing and useful examples. |
| NVIDIA (`nvidia/nemotron-3.5-lightning-30b-a3b`) | Patient Teacher | 15.75 | 4 | Clear step-by-step explanation with examples. |
| NVIDIA (`nvidia/nemotron-3.5-lightning-30b-a3b`) | Strict Examiner | 4.07 | 4 | Concise, structured, and technically relevant. |
| NVIDIA (`nvidia/nemotron-3.5-lightning-30b-a3b`) | Cricket Friend | 9.42 | 3 | Relevant analogy, but output was cut off. |
| OpenAI (`gpt-4o-mini`) | Patient Teacher | 7.68 | 4 | Beginner-friendly explanation and real-world examples. |
| OpenAI (`gpt-4o-mini`) | Strict Examiner | 3.85 | 4 | Concise and technically clear. |
| OpenAI (`gpt-4o-mini`) | Cricket Friend | 4.30 | 4 | Accessible cricket example and clear summary. |
| Ollama (`qwen3.5:4b`) | Patient Teacher | 133.96 | 3 | Helpful examples, but output was cut off. |
| Ollama (`qwen3.5:4b`) | Strict Examiner | 42.39 | 5 | Concise, accurate, and distinguishes agents from chatbots. |
| Ollama (`qwen3.5:4b`) | Cricket Friend | 119.36 | 3 | Engaging analogy, but output was cut off. |

All models received the same question and three system-prompt styles. NVIDIA's
first run returned empty text because its default thinking mode used the
512-token output budget. The NVIDIA rows above are from a rerun with thinking
disabled; the other rows are from the initial sequential run. Quality scores
are subjective, and the 512-token limit cut off some longer answers.

### Quality scale

- **1:** Incorrect or not useful.
- **2:** Some relevant content, but important errors or gaps.
- **3:** Mostly useful, with noticeable gaps or generic wording.
- **4:** Clear, relevant, and mostly accurate.
- **5:** Clear, accurate, complete, and well matched to the system prompt.

The first local request may include model startup time; later local requests may
be faster. Cloud latency and cost depend on the provider, model, region, account
limits, and current pricing. Check the current model catalog and account limits
before drawing a cost conclusion.

## Learnings

- **Open weights vs. closed models:** Open-weight models can often be downloaded
  and run or fine-tuned, subject to their specific licenses. Weights do not
  necessarily include training data or the original training pipeline. Closed
  models are generally accessed through a provider API. Model families can
  contain exceptions, so check the license for the exact model. The Groq-hosted
  `gpt-oss` model has open weights; model openness and the service hosting it
  are separate questions.
- **Local Ollama vs. cloud Groq:** Local inference keeps prompts on the local
  machine for this direct model call and avoids per-request cloud inference
  charges, but uses local memory/compute and may be slower. Groq sends prompts
  to a cloud service and may provide fast inference, subject to its privacy
  terms, account limits, and pricing.
- **Model comparison:** Compare answer quality, latency, context-window limits,
  cost, and free/account limits. Context sizes and pricing vary by model and can
  change; confirm them in the provider's current documentation. `ollama show`
  reports a 262,144-token context for the pulled `qwen3.5:4b` model. Current
  Groq pricing and account/free limits were not independently measured here.
- **LangChain ecosystem:** `langchain-core` defines common model/message
  interfaces; integration packages such as `langchain-groq` and
  `langchain-ollama` connect providers; `langchain` adds higher-level
  components; LangGraph supports stateful workflows; LangSmith supports
  tracing and evaluation.
- **Model swapping:** StudyBuddy calls `get_llm()` without needing to know the
  backend. Change `LLM_PROVIDER` in `.env` to `groq` or `ollama`; set
  `OLLAMA_MODEL` to the local model name. The existing OpenAI option remains
  available.

## LinkedIn draft

Day 3 — Open vs. Closed Models

I learned that open-weight models can be run or fine-tuned subject to their
licenses, while closed models are generally accessed through a provider API.
I compared the same three prompt styles across large and small Groq, NVIDIA
Nemotron, OpenAI, and my local Ollama model. Groq was fastest in this run;
Ollama ran locally but was much slower. Quality scores are my subjective
ratings, and some answers were cut off by the token limit.

Repo: https://github.com/arifunsari/studybuddy-14days

Thanks to @Indian Data Club and then @Codebasics for the learning challenge.

#14DaysOfAIAgents #Ollama #Groq #LLM
