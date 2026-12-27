"""Session token accounting and request reservations for StudyBuddy."""

from __future__ import annotations

import math
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


class UsageCaptureCallback(BaseCallbackHandler):
    """Collect provider-reported AIMessage usage for one user request."""

    def __init__(self) -> None:
        self.llm_calls = 0
        self.metadata_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self.llm_calls += 1
        generation = next(
            (item for group in response.generations for item in group), None
        )
        message = getattr(generation, "message", None)
        usage = getattr(message, "usage_metadata", None)
        if not usage:
            return

        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", input_tokens + output_tokens) or 0)
        self.metadata_calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens or input_tokens + output_tokens


def estimate_input_tokens(text: str) -> int:
    """Conservatively estimate prompt tokens when a tokenizer is unavailable."""
    return max(1, math.ceil(len(text) / 2.5) + 8)


def request_reservation(
    prompt_text: str,
    output_reserve: int,
    *,
    followup_prompt_reserve: int = 0,
) -> int:
    """Reserve an estimated input plus the model's configured output ceiling."""
    return estimate_input_tokens(prompt_text) + followup_prompt_reserve + output_reserve


def new_session_usage() -> dict[str, Any]:
    return {
        "total_tokens": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "requests": 0,
        "actual_requests": 0,
        "estimated_requests": 0,
        "by_model": {},
        "events": [],
    }


def record_successful_request(
    usage: dict[str, Any],
    capture: UsageCaptureCallback,
    *,
    provider: str,
    model: str,
    mode: str,
    estimated_input: int,
    output_reserve: int,
) -> dict[str, Any]:
    """Add actual provider usage, or a clearly marked conservative estimate."""
    has_complete_metadata = (
        capture.llm_calls > 0 and capture.metadata_calls == capture.llm_calls
    )
    if has_complete_metadata:
        input_tokens = capture.input_tokens
        output_tokens = capture.output_tokens
        total_tokens = capture.total_tokens
        estimated = False
    else:
        input_tokens = estimated_input
        output_tokens = output_reserve
        estimated_total = input_tokens + output_tokens
        total_tokens = max(estimated_total, capture.total_tokens)
        estimated = True

    usage["input_tokens"] += input_tokens
    usage["output_tokens"] += output_tokens
    usage["total_tokens"] += total_tokens
    usage["requests"] += 1
    key = f"{provider}/{model}"
    model_totals = usage["by_model"].setdefault(
        key, {"tokens": 0, "requests": 0, "estimated_requests": 0}
    )
    model_totals["tokens"] += total_tokens
    model_totals["requests"] += 1
    if estimated:
        usage["estimated_requests"] += 1
        model_totals["estimated_requests"] += 1
    else:
        usage["actual_requests"] += 1

    event = {
        "provider": provider,
        "model": model,
        "mode": mode,
        "tokens": total_tokens,
        "estimated": estimated,
        "llm_calls": capture.llm_calls,
    }
    usage["events"].append(event)
    return event
