"""Reusable document chunking and local embedding helpers for StudyBuddy."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def split_docs(
    docs: Iterable[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split documents into overlapping text chunks, preserving metadata.

    Empty and whitespace-only documents are ignored. Recursive separators try
    paragraph, line, and word boundaries before falling back to characters.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ValueError("chunk_overlap must be a non-negative integer smaller than chunk_size.")

    documents = list(docs)
    if any(not isinstance(document, Document) for document in documents):
        raise TypeError("docs must contain only LangChain Document objects.")
    nonempty = [
        document
        for document in documents
        if document.page_content and document.page_content.strip()
    ]
    if not nonempty:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(nonempty)


def _make_embedding_model(model_name: str):
    """Construct the CPU-backed Hugging Face embedding model."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as error:
        raise RuntimeError(
            "Local embeddings need langchain-huggingface and sentence-transformers. "
            "Install the project requirements and try again."
        ) from error

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Return a cached local Sentence Transformers embedding model."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty Hugging Face model ID.")
    return _load_embeddings(model_name.strip())


@lru_cache(maxsize=2)
def _load_embeddings(model_name: str):
    """Load once per model name; failed loads are not cached."""
    try:
        return _make_embedding_model(model_name)
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"Could not initialize local embedding model {model_name!r}. "
            "Check the model name, installed dependencies, and Hugging Face cache/network access."
        ) from error


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Calculate cosine similarity; return 0.0 if either vector has zero norm."""
    vector_a = np.asarray(a, dtype=float)
    vector_b = np.asarray(b, dtype=float)
    if vector_a.ndim != 1 or vector_b.ndim != 1:
        raise ValueError("Cosine similarity expects two one-dimensional vectors.")
    if vector_a.shape != vector_b.shape:
        raise ValueError("Cosine similarity vectors must have the same dimensions.")
    norm_product = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if norm_product == 0:
        return 0.0
    return float(np.dot(vector_a, vector_b) / norm_product)
