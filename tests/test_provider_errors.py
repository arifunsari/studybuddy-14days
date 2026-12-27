from studybuddy.provider_errors import provider_error_message


class FakeProviderError(Exception):
    def __init__(self, status_code=None, code=None):
        super().__init__("Request failed; sensitive details omitted")
        self.status_code = status_code
        self.code = code


def test_missing_api_key_message_remains_actionable():
    error = ValueError("OPENAI_API_KEY is missing.")

    assert "OPENAI_API_KEY is missing" in provider_error_message(error, "OpenAI", "gpt-6-luna")


def test_invalid_key_is_explained_without_raw_provider_error():
    message = provider_error_message(FakeProviderError(status_code=401), "OpenAI", "gpt-6-luna")

    assert "rejected the API key" in message
    assert "Sensitive" not in message


def test_quota_rate_limit_access_and_unsupported_model_messages():
    cases = [
        (FakeProviderError(status_code=402), "quota or credits"),
        (FakeProviderError(status_code=429), "rate limit"),
        (FakeProviderError(status_code=403), "not available"),
        (FakeProviderError(status_code=404), "could not find model"),
    ]

    for error, expected in cases:
        assert expected in provider_error_message(error, "OpenAI", "gpt-6-luna")


def test_timeout_and_network_errors_are_distinguished():
    timeout = type("APITimeoutError", (Exception,), {})()
    connection = type("APIConnectionError", (Exception,), {})()

    assert "timed out" in provider_error_message(timeout, "OpenAI", "gpt-6-luna")
    assert "Could not connect" in provider_error_message(connection, "OpenAI", "gpt-6-luna")
