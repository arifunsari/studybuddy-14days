from studybuddy.model_settings import models_for_provider


def test_openai_models_are_supported_by_existing_adapter(monkeypatch):
    assert models_for_provider("OpenAI") == [
        "gpt-6-luna",
        "gpt-6.1-terra",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
    ]


def test_ollama_only_lists_models_returned_by_local_service():
    assert models_for_provider("Ollama", ["qwen3.5:4b", "llama3.2:3b"]) == [
        "qwen3.5:4b",
        "llama3.2:3b",
    ]
    assert models_for_provider("Ollama", []) == []
