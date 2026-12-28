"""Document loaders used by StudyBuddy's notes summariser."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader, WebBaseLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv"}


def _load_path(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        documents = PyPDFLoader(str(path)).load()
    elif suffix == ".txt":
        documents = TextLoader(str(path), autodetect_encoding=True).load()
    elif suffix == ".csv":
        documents = CSVLoader(str(path), autodetect_encoding=True).load()
    else:
        return []

    for document in documents:
        document.metadata.setdefault("source", str(path))
    return documents


def _report_error(path: Path, error: Exception) -> None:
    message = f"Could not load {path.name}: {error}"
    logger.warning(message)


def load_file(path: str | Path) -> list[Document]:
    """Load one supported file, returning an empty list after read failures."""
    source = Path(path)
    if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return []
    try:
        if source.suffix.lower() in {".txt", ".csv"} and source.stat().st_size == 0:
            return [Document(page_content="", metadata={"source": str(source)})]
        return _load_path(source)
    except Exception as error:
        _report_error(source, error)
        return []


def load_all(folder: str | Path) -> list[Document]:
    """Load PDF and TXT files from one folder, reporting per-file failures.

    Empty text files are returned as an empty-content Document so callers can
    show their metadata and explain that there is nothing to summarise.
    Unsupported files and subdirectories are ignored.
    """
    folder_path = Path(folder)
    if not folder_path.exists() or not folder_path.is_dir():
        raise ValueError(f"Document folder does not exist: {folder_path}")

    documents: list[Document] = []
    for path in sorted(folder_path.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_file() or path.suffix.lower() not in {".pdf", ".txt"}:
            continue
        documents.extend(load_file(path))
    return documents


def load_uploaded_file(filename: str, content: bytes) -> list[Document]:
    """Load a Streamlit upload from a temporary directory without overwriting.

    Only the filename's basename and supported suffix are used. The temporary
    copy is removed after extraction, and returned source metadata uses the
    original display filename rather than the temporary path.
    """
    safe_name = Path(filename).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only PDF, TXT, and CSV files are supported.")
    if not content:
        raise ValueError("The uploaded file is empty.")

    with tempfile.TemporaryDirectory(prefix="studybuddy-upload-") as temporary_dir:
        temporary_path = Path(temporary_dir) / f"upload{suffix}"
        temporary_path.write_bytes(content)
        documents = load_file(temporary_path)
        if not documents:
            raise ValueError(f"Could not read {safe_name}; the file is damaged or unreadable.")

    for document in documents:
        document.metadata["source"] = safe_name
        document.metadata["filename"] = safe_name
    return documents


def load_webpage(url: str, *, timeout: float = 20) -> list[Document]:
    """Load the main article content from a public HTTP(S) webpage."""
    cleaned_url = url.strip()
    parsed = urlsplit(cleaned_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Enter a valid webpage URL beginning with http:// or https://.")
    if parsed.username or parsed.password:
        raise ValueError("Webpage URLs must not contain login credentials.")

    try:
        documents = WebBaseLoader(
            web_paths=(cleaned_url,),
            requests_kwargs={"timeout": timeout},
            raise_for_status=True,
            show_progress=False,
        ).load()
    except Exception as error:
        _report_error(Path(parsed.hostname), error)
        raise ValueError("Could not load that webpage. Check the URL and try again.") from error
    if not documents or not document_text(documents):
        raise ValueError("The webpage did not contain readable text to summarise.")
    for document in documents:
        document.metadata.setdefault("source", cleaned_url)
    return documents


def document_text(documents: Iterable[Document]) -> str:
    """Join non-empty page text in document order."""
    return "\n\n".join(
        document.page_content.strip()
        for document in documents
        if document.page_content and document.page_content.strip()
    )
