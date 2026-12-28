from pathlib import Path

import pytest
from langchain_core.documents import Document
from pypdf import PdfWriter

from studybuddy.loaders import load_all, load_file, load_uploaded_file, load_webpage


def test_load_all_reads_txt_and_pdf_and_ignores_unsupported(tmp_path: Path):
    text_path = tmp_path / "notes.txt"
    text_path.write_text("Linear regression predicts a numeric value.", encoding="utf-8")
    unsupported_path = tmp_path / "notes.csv"
    unsupported_path.write_text("x,y", encoding="utf-8")
    pdf_path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    with pdf_path.open("wb") as output:
        writer.write(output)

    documents = load_all(tmp_path)

    assert len(documents) == 2
    text_document = next(item for item in documents if item.metadata["source"].endswith("notes.txt"))
    pdf_document = next(item for item in documents if item.metadata["source"].endswith("blank.pdf"))
    assert "Linear regression" in text_document.page_content
    assert "page" not in text_document.metadata
    assert pdf_document.metadata["page"] == 0
    assert pdf_document.metadata["source"].endswith("blank.pdf")


def test_empty_text_is_returned_with_metadata_and_unreadable_file_is_skipped(tmp_path, caplog):
    empty_path = tmp_path / "empty.txt"
    empty_path.write_bytes(b"")
    corrupt_path = tmp_path / "broken.pdf"
    corrupt_path.write_bytes(b"not a pdf")

    documents = load_all(tmp_path)

    assert len(documents) == 1
    assert documents[0].page_content == ""
    assert documents[0].metadata["source"].endswith("empty.txt")
    assert "Could not load broken.pdf" in caplog.text


def test_upload_uses_display_filename_and_does_not_write_into_project(tmp_path):
    content = b"A TXT upload is decoded as text."

    documents = load_uploaded_file("../my-notes.txt", content)

    assert documents[0].page_content == content.decode()
    assert documents[0].metadata["source"] == "my-notes.txt"
    assert documents[0].metadata["filename"] == "my-notes.txt"
    assert not (tmp_path / "my-notes.txt").exists()


def test_single_unsupported_file_is_ignored(tmp_path):
    path = tmp_path / "notes.docx"
    path.write_bytes(b"not supported")

    assert load_file(path) == []


def test_csv_upload_extracts_rows_and_preserves_display_metadata():
    documents = load_uploaded_file("../grades.csv", b"name,score\nAri,90\n")

    assert len(documents) == 1
    assert "name: Ari" in documents[0].page_content
    assert "score: 90" in documents[0].page_content
    assert documents[0].metadata["source"] == "grades.csv"
    assert documents[0].metadata["filename"] == "grades.csv"


def test_webpage_url_validation_and_loading(monkeypatch):
    import studybuddy.loaders as loaders

    with pytest.raises(ValueError, match="valid webpage URL"):
        load_webpage("file:///etc/passwd")

    class FakeWebLoader:
        def __init__(self, **kwargs):
            assert kwargs["web_paths"] == ("https://example.com/notes",)

        def load(self):
            return [Document(page_content="Web notes", metadata={"title": "Notes"})]

    monkeypatch.setattr(loaders, "WebBaseLoader", FakeWebLoader)
    documents = load_webpage("https://example.com/notes")

    assert documents[0].page_content == "Web notes"
    assert documents[0].metadata["source"] == "https://example.com/notes"
