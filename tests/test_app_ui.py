import importlib
from html import unescape
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from streamlit.testing.v1 import AppTest

from studybuddy.schemas import FlashcardSet


class FakeSelectedModel:
    def __init__(self, selected_models):
        self.selected_models = selected_models

    def invoke(self, messages, config=None):
        self.selected_models.append((messages[-1].content, config is not None))
        config["callbacks"][0].on_llm_end(
            LLMResult(
                generations=[
                    [
                        ChatGeneration(
                            message=AIMessage(
                                content="A tested StudyBuddy answer.",
                                usage_metadata={
                                    "input_tokens": 20,
                                    "output_tokens": 8,
                                    "total_tokens": 28,
                                },
                            )
                        )
                    ]
                ]
            )
        )
        return AIMessage(content="A tested StudyBuddy answer.")


def test_chat_model_switching_history_and_other_modes(monkeypatch):
    settings = importlib.import_module("studybuddy.model_settings")
    chains = importlib.import_module("studybuddy.chains")
    llm = importlib.import_module("studybuddy.llm")

    monkeypatch.setattr(settings, "list_ollama_models", lambda: ["qwen3.5:4b", "llama3.2:3b"])
    monkeypatch.setattr(settings, "missing_provider_setting", lambda _: None)
    model_requests = []
    fake_model = FakeSelectedModel(model_requests)
    selected = []
    monkeypatch.setattr(
        llm,
        "get_cached_llm",
        lambda provider, model: (selected.append((provider, model)) or fake_model),
    )

    class FakeStudyChain:
        def invoke(self, inputs, config=None):
            return "- First takeaway\n- Second takeaway\n- Third takeaway"

    flashcards = FlashcardSet(
        flashcards=[{"question": f"Question {i}", "answer": f"Answer {i}"} for i in range(5)]
    )
    monkeypatch.setattr(chains, "build_chains", lambda model: (None, FakeStudyChain()))
    monkeypatch.setattr(chains, "make_flashcards", lambda topic, llm, config: flashcards)

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    assert not app.exception
    assert app.chat_input[0].placeholder == "Ask a question about AI, Machine Learning, Python..."
    initial_markdown = unescape("\n".join(item.value for item in app.markdown))
    for heading in (
        "MODEL & SETTINGS",
        "CONVERSATION",
        "Ask StudyBuddy anything",
        "Token Usage",
        "Quick Actions",
        "Example Questions",
    ):
        assert heading in initial_markdown
    assert "studybuddy-section-header" in initial_markdown

    app.chat_input[0].set_value("Explain AI agents").run(timeout=30)
    assert not app.exception
    assert len(app.session_state.chat_history) == 3
    assert app.session_state.studybuddy_usage["total_tokens"] == 28
    assert selected[-1][0] == "ollama"

    app.selectbox[0].set_value("OpenAI").run(timeout=30)
    assert len(app.session_state.chat_history) == 3
    app.selectbox[1].set_value("gpt-6.1-terra").run(timeout=30)
    app.chat_input[0].set_value("What is an LLM?").run(timeout=30)
    assert not app.exception
    assert selected[-1] == ("openai", "gpt-6.1-terra")
    assert len(app.session_state.chat_history) == 5
    assert app.session_state.studybuddy_usage["total_tokens"] == 56

    app.radio[0].set_value("Explain").run(timeout=30)
    assert any("Explain a topic" in item.value for item in app.markdown)
    app.text_input[0].set_value("Neural networks").run(timeout=30)
    next(button for button in app.button if button.label == "Explain Topic").click().run(timeout=30)
    assert not app.exception
    assert any("First takeaway" in item.value for item in app.markdown)

    app.radio[0].set_value("Flashcards").run(timeout=30)
    assert any("Create revision flashcards" in item.value for item in app.markdown)
    app.text_input[0].set_value("Prompt engineering").run(timeout=30)
    next(button for button in app.button if button.label == "Generate Flashcards").click().run(timeout=30)
    assert not app.exception
    assert len(app.expander) == 5

    next(button for button in app.button if button.label == "Clear Conversation").click().run(timeout=30)
    assert app.session_state.chat_history == []
    assert app.session_state.studybuddy_usage["total_tokens"] > 0


def test_exhausted_session_budget_blocks_chat_request(monkeypatch):
    settings = importlib.import_module("studybuddy.model_settings")
    llm = importlib.import_module("studybuddy.llm")
    monkeypatch.setattr(settings, "list_ollama_models", lambda: ["qwen3.5:4b"])
    monkeypatch.setattr(settings, "missing_provider_setting", lambda _: None)
    called = []
    monkeypatch.setattr(llm, "get_cached_llm", lambda *args: called.append(args))

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    usage = dict(app.session_state.studybuddy_usage)
    usage["total_tokens"] = 100000
    app.session_state.studybuddy_usage = usage
    app.chat_input[0].set_value("This should be blocked").run(timeout=30)

    assert not called
    assert any(
        "Your StudyBuddy token budget has been reached" in item.value
        for item in app.error
    )


def test_document_summary_mode_shows_file_metadata_and_method_options(monkeypatch):
    import studybuddy.loaders as loaders
    settings = importlib.import_module("studybuddy.model_settings")
    monkeypatch.setattr(settings, "list_ollama_models", lambda: ["qwen3.5:4b"])
    monkeypatch.setattr(settings, "missing_provider_setting", lambda _: None)
    monkeypatch.setattr(
        loaders,
        "load_file",
        lambda path: [
            Document(
                page_content="Linear regression predicts a numeric label.",
                metadata={"source": str(path), "page": 0},
            )
        ],
    )

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    app.radio[0].set_value("Summarise My Notes").run(timeout=30)
    app.session_state["summary_source_kind"] = "Project data"
    app.run(timeout=30)

    assert not app.exception
    markdown = unescape("\n".join(item.value for item in app.markdown))
    assert "Understand Your Documents with AI" in markdown
    assert any(item.label == "Summarise My Document" for item in app.button)
    assert "Selected document(s):" in markdown
    assert any(item.label.startswith("Document metadata") for item in app.expander)
    method_picker = next(item for item in app.selectbox if item.label == "Choose Summarisation Method")
    assert method_picker.value == "Auto"
    assert method_picker.options == ["Auto (Recommended)", "Stuff", "Map-Reduce"]
