from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from studybuddy.token_usage import (
    UsageCaptureCallback,
    estimate_input_tokens,
    new_session_usage,
    record_successful_request,
    request_reservation,
)


def test_request_reservation_includes_input_and_output_ceiling():
    prompt = "Explain neural networks to a beginner."

    assert request_reservation(prompt, 512) == estimate_input_tokens(prompt) + 512


def test_provider_reported_usage_is_counted_as_actual():
    capture = UsageCaptureCallback()
    capture.on_llm_end(
        LLMResult(
            generations=[
                [
                    ChatGeneration(
                        message=AIMessage(
                            content="A short answer",
                            usage_metadata={
                                "input_tokens": 31,
                                "output_tokens": 12,
                                "total_tokens": 43,
                            },
                        )
                    )
                ]
            ]
        )
    )

    usage = new_session_usage()
    event = record_successful_request(
        usage,
        capture,
        provider="openai",
        model="gpt-4o-mini",
        mode="Chat",
        estimated_input=50,
        output_reserve=512,
    )

    assert usage["total_tokens"] == 43
    assert usage["input_tokens"] == 31
    assert usage["output_tokens"] == 12
    assert usage["actual_requests"] == 1
    assert usage["estimated_requests"] == 0
    assert event["estimated"] is False


def test_missing_provider_usage_is_charged_as_a_labeled_estimate():
    usage = new_session_usage()
    event = record_successful_request(
        usage,
        UsageCaptureCallback(),
        provider="ollama",
        model="qwen3.5:4b",
        mode="Flashcards",
        estimated_input=44,
        output_reserve=512,
    )

    assert usage["total_tokens"] == 556
    assert usage["estimated_requests"] == 1
    assert usage["by_model"]["ollama/qwen3.5:4b"]["requests"] == 1
    assert event["estimated"] is True
