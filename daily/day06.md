# Day 6 — A Chatbot That Remembers

## Problem: LLMs are stateless

A chat model does not automatically remember earlier requests. Each call only
has the context sent with that call. StudyBuddy supplies a Python list of
messages on every turn so the model can use the current conversation.

## Conversation messages

LangChain's message classes identify each part of the conversation:

- `SystemMessage` contains the StudyBuddy persona and behavior instructions.
- `HumanMessage` contains a student's message.
- `AIMessage` contains the assistant's reply.

The system message asks StudyBuddy to be friendly and encouraging, explain
concepts for beginners, help with exam preparation, end explanations with a
short understanding check, and avoid inventing personal details not present in
the supplied history.

## Memory and trimming

`studybuddy.chat.chat(history, user_text)` adds the human message, sends the
system prompt and conversation to the configured model, then stores its
`AIMessage` response and returns both the response and updated history.
Duplicate system messages are removed and the canonical StudyBuddy prompt is
kept at the start of the list.

Conversation history consumes tokens on every request. Larger prompts can
increase inference latency and may exceed a model's context limit. StudyBuddy
keeps the system message and the most recent four conversation messages after
trimming. As a result, details that have fallen out of this window may no
longer be available to the model.

## Model configuration

The chatbot uses the existing `get_llm()` configuration and does not embed
credentials. Set `LLM_PROVIDER=ollama` and `OLLAMA_MODEL` (and, if needed,
`OLLAMA_BASE_URL`) for a local Ollama model. To use OpenAI, set
`LLM_PROVIDER=openai`, `OPENAI_API_KEY`, and optionally `OPENAI_MODEL` in the
ignored local `.env` file. The existing default is preserved; no provider
fallback is performed.

In the configured environment, a one-turn OpenAI smoke check succeeded. The
Ollama smoke check could not complete: its server reported that it could not
allocate memory while starting the configured local model.

## Run StudyBuddy

From the repository root, activate the project's environment or use its
interpreter:

```powershell
.\.venv\Scripts\python.exe daily\day-06\chat.py
```

Type `exit` or `quit` to end the chat. The conversation remains in memory for
that terminal session only.

Run the memory tests without calling a live provider:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_chat.py -q
```

## Memory test observation

The mocked test supplies a name and exam date, then asks for both while they
are still in the conversation window; the model can answer from those messages.
After unrelated turns trim those details out, the mock reports that the
information is no longer available. This verifies what context was provided,
not the factual accuracy of a live model's response.

## Key takeaway

Conversation memory in this version is explicit context management: StudyBuddy
resends a bounded list of LangChain messages on each turn rather than relying
on the model to remember prior calls.
