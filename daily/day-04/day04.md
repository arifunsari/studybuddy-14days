# Day 04 - Prompt Templates and Your First Chain

## What I Learned

1. **Prompt templates** keep reusable instructions separate from input values.
2. **LCEL** connects prompts, models, and other runnables with `|`.
3. **StrOutputParser** turns a model message into plain text.
4. **Workflows vs Agents:** a workflow follows fixed steps; an agent can
   dynamically choose actions or tools.
5. **Batch processing** runs a chain for multiple inputs and returns results
   in input order.

## Explain Chain

`explain_chain` uses a `ChatPromptTemplate` to combine a learner level and topic,
sends the formatted messages to the configured LLM, and parses the response:

```text
Prompt -> LLM -> StrOutputParser -> Explanation text
```

The same template can explain different topics for school, college, or
professional learners.

## Study Chain

`study_chain` reuses `explain_chain`, then passes its explanation into a second
prompt that requests exactly three revision points:

```text
Topic and level -> Explanation -> Revision-points prompt -> Three-point text
```

Both steps share one configured model instance. The Day 04 script sets the
provider to NVIDIA explicitly and runs the three study inputs sequentially.

## Example Inputs

- `{"level": "college", "topic": "tokens"}`
- `{"level": "college", "topic": "temperature"}`
- `{"level": "college", "topic": "context window"}`

## Example Outputs

Pending: no live NVIDIA API demonstration has been run for this Day 04 script.
The program prints actual model responses when run; it does not use sample or
fabricated responses.

## Workflow vs Agent

"A workflow follows predefined steps designed by the developer, while an AI agent dynamically decides which actions or tools to use."

## How to Run

From the repository root in PowerShell, configure `NVIDIA_API_KEY` and a model
available to your NVIDIA trial account in `.env`. The existing configuration
uses `DEFAULT_MODEL`; `MODEL_MEDIUM` is also accepted as a fallback.

```powershell
.\.venv\Scripts\python.exe daily\day-04\day04.py
```

The script makes seven NVIDIA requests: one explanation request, then two
requests for each of the three study topics. It uses no automatic provider
fallback or retry.

Run the offline tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_chains tests.test_llm_config -v
```

## What I Understood

- Templates make instructions reusable while topic and level remain inputs.
- LCEL's `|` operator connects each stage into one runnable chain.
- `StrOutputParser` gives the next step a plain Python string instead of a
  message object.
- One chain can feed its text into another chain by mapping that string to the
  revision prompt's `text` variable.
- `.batch()` applies the same workflow to several inputs and keeps outputs
  aligned with the input order.

## Completion Checklist

- [x] Prompt templates, LCEL composition, and output parsing implemented.
- [x] Explanation and two-step study chains implemented.
- [x] Offline unit tests added.
- [ ] Run the NVIDIA demonstration locally and review the real outputs.
