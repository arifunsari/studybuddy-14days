import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from studybuddy import chat as chat_module
from studybuddy.chat import MAX_HISTORY_MESSAGES, SYSTEM_PROMPT, chat


class FakeModel:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        text = " ".join(
            str(message.content)
            for message in messages
            if isinstance(message, HumanMessage)
        )
        if "What is my name and exam date?" in text:
            answer = (
                "Your name is Arif and your exam is on June 12."
                if "My name is Arif." in text and "My exam is on June 12." in text
                else "I don't have that information in the recent conversation."
            )
        else:
            answer = "Got it. What would you like to study next?"
        return AIMessage(content=answer)


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(chat_module, "get_llm", lambda: model)
    return model


def test_empty_history_adds_one_system_user_and_ai_message(fake_model):
    history = []

    response, updated_history = chat(history, "  Explain AI agents.  ")

    assert updated_history is history
    assert isinstance(response, AIMessage)
    assert len(history) == 3
    assert isinstance(history[0], SystemMessage)
    assert history[0].content == SYSTEM_PROMPT
    assert isinstance(history[1], HumanMessage)
    assert history[1].content == "Explain AI agents."
    assert history[2] == response


def test_model_receives_history_and_system_message_is_not_duplicated(fake_model):
    history = [
        SystemMessage(content="Old system prompt"),
        HumanMessage(content="Earlier question"),
        AIMessage(content="Earlier answer"),
        SystemMessage(content="Duplicate system prompt"),
    ]

    chat(history, "Follow-up question")

    sent_messages = fake_model.calls[0]
    assert sent_messages[0].content == SYSTEM_PROMPT
    assert sum(isinstance(message, SystemMessage) for message in sent_messages) == 1
    assert [message.content for message in sent_messages[1:]] == [
        "Earlier question",
        "Earlier answer",
        "Follow-up question",
    ]


def test_long_history_is_trimmed_to_system_and_last_four_messages(fake_model):
    history = []
    for index in range(3):
        chat(history, f"Question {index}")

    assert len(history) == MAX_HISTORY_MESSAGES + 1
    assert isinstance(history[0], SystemMessage)
    sent_messages = fake_model.calls[-1]
    assert len(sent_messages) == MAX_HISTORY_MESSAGES + 1
    assert sent_messages[0].content == SYSTEM_PROMPT
    assert all(
        message.content != "Question 0"
        for message in sent_messages
        if isinstance(message, HumanMessage)
    )
    assert [message.content for message in history[1::2]] == [
        "Question 1",
        "Question 2",
    ]

    chat(history, "Question 3")

    assert len(history) == MAX_HISTORY_MESSAGES + 1
    assert history[0].content == SYSTEM_PROMPT
    assert [message.content for message in history[1::2]] == [
        "Question 2",
        "Question 3",
    ]


def test_conversation_recalls_details_before_trimming_then_forgets_removed_details(
    fake_model,
):
    history = []
    chat(history, "My name is Arif. My exam is on June 12.")

    response, history = chat(history, "What is my name and exam date?")
    assert "Arif" in response.content
    assert "June 12" in response.content

    chat(history, "Let's review algebra.")
    chat(history, "Now review geometry.")
    response, history = chat(history, "What is my name and exam date?")

    assert "don't have that information" in response.content
    assert len(history) == MAX_HISTORY_MESSAGES + 1
    assert history[0].content == SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("user_text", "error"),
    [
        ("  ", ValueError),
        (None, TypeError),
    ],
)
def test_invalid_user_input_does_not_change_history(
    fake_model, user_text, error
):
    history = []

    with pytest.raises(error):
        chat(history, user_text)

    assert history == []
    assert fake_model.calls == []


def test_empty_history_can_be_none(fake_model):
    response, history = chat(None, "Hello")

    assert response.content
    assert len(history) == 3
