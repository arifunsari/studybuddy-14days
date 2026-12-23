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

Use `--temperature 0` (or another value) to repeat the comparison at a different
temperature. Quality ratings below are provisional assistant ratings; review
the answers and adjust them to your own judgment.

## Results

| Model | Prompt | Latency (seconds) | Quality (1–5) | Notes |
|---|---|---:|---:|---|
| Groq large (`openai/gpt-oss-120b`) | Patient Teacher | 1.98 | 4 | Clear and beginner-friendly; answer reached the 512-token cap. |
| Groq large (`openai/gpt-oss-120b`) | Strict Examiner | 1.52 | 4 | Technically detailed; answer was cut off at the output limit. |
| Groq large (`openai/gpt-oss-120b`) | Cricket Friend | 1.82 | 4 | Used several relevant cricket analogies; answer was cut off at the limit. |
| Groq small (`allam-2-7b`) | Patient Teacher | 1.09 | 3 | Understandable, but added unnecessary self-awareness discussion. |
| Groq small (`allam-2-7b`) | Strict Examiner | 0.96 | 3 | Correct general idea, but less concise and precise than requested. |
| Groq small (`allam-2-7b`) | Cricket Friend | 0.91 | 4 | Strong cricket framing and accessible examples. |

The first local trial with `qwen3.5:4b` took 97–132 seconds per answer and
returned empty visible content. Ollama reports thinking enabled by default;
`get_llm()` now disables reasoning for chat output. A follow-up prompt returned
visible content but still took 99.18 seconds. Since local inference remains
slow on this laptop, the results table uses the task's two-cloud-model fallback.
Add `--include-local` to try the local model again.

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
I built a comparison of the same three prompts on large and small Groq models,
recording latency and subjective quality scores. My local Ollama model was too
slow for this laptop, so I used the challenge's two-cloud-model fallback.

Repo: https://github.com/arifunsari/studybuddy-14days

Thanks to @Indian Data Club and then @Codebasics for the learning challenge.

#14DaysOfAIAgents #Ollama #Groq #LLM
