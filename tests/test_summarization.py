import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from studybuddy.chains import SummarizationError, select_summary_method, summarise_chain


def fake_summarizer(calls):
    def summarize(prompt_value):
        text = prompt_value.to_messages()[-1].content
        calls.append(text)
        return AIMessage(
            content=(
                "Key Takeaways\n- Main idea\n"
                "Main Concepts\n- Core concept\n"
                "Important Points\n- Review details"
            )
        )

    return RunnableLambda(summarize)


def test_stuff_summarisation_uses_one_prompt_and_returns_structured_text():
    calls = []
    result = summarise_chain(
        [Document(page_content="Linear regression models a numeric label.", metadata={"page": 1})],
        llm=fake_summarizer(calls),
        method="stuff",
    )

    assert result.method == "Stuff"
    assert result.document_count == 1
    assert result.chunk_count == 1
    assert len(calls) == 1
    assert "Key Takeaways" in result.summary
    assert "Linear regression" in calls[0]


def test_map_reduce_chunks_long_document_and_reduces_summaries():
    calls = []
    text = "Linear regression uses features to predict a label. " * 30
    result = summarise_chain(
        [Document(page_content=text, metadata={"source": "notes.txt"})],
        llm=fake_summarizer(calls),
        method="Map-Reduce",
        chunk_size=100,
        chunk_overlap=10,
    )

    assert result.method == "Map-Reduce"
    assert result.chunk_count > 1
    assert len(calls) > result.chunk_count
    assert all(len(chunk) < 200 for chunk in calls[: result.chunk_count])
    assert "Important Points" in result.summary


def test_stuff_rejects_text_that_exceeds_limit():
    with pytest.raises(SummarizationError, match="Choose Map-Reduce"):
        summarise_chain(
            [Document(page_content="word " * 20)],
            llm=fake_summarizer([]),
            method="Stuff",
            chunk_size=30,
            chunk_overlap=5,
        )


@pytest.mark.parametrize("documents", [[], [Document(page_content="  ")]])
def test_empty_document_input_has_clear_error(documents):
    with pytest.raises(SummarizationError, match="document"):
        summarise_chain(documents, llm=fake_summarizer([]))


def test_invalid_method_and_chunk_settings_are_rejected():
    docs = [Document(page_content="A short topic.")]
    with pytest.raises(ValueError, match="Choose Auto, Stuff, or Map-Reduce"):
        summarise_chain(docs, llm=fake_summarizer([]), method="automatic")
    with pytest.raises(ValueError, match="overlap smaller"):
        summarise_chain(docs, llm=fake_summarizer([]), chunk_size=10, chunk_overlap=10)


def test_auto_chooses_stuff_for_short_text_and_map_reduce_for_long_text():
    assert select_summary_method("Short notes.", "Auto") == "Stuff"
    assert select_summary_method("x" * 5000, "Auto") == "Map-Reduce"


def test_stuff_checks_conservative_context_budget():
    with pytest.raises(SummarizationError, match="safe Stuff context budget"):
        summarise_chain(
            [Document(page_content="x" * 1400)],
            llm=fake_summarizer([]),
            method="Stuff",
            context_window_tokens=1024,
            chunk_size=4000,
        )
