"""Reusable document chunking, embeddings, and Chroma vector store helpers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from studybuddy.loaders import load_all

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DATA_FOLDER = "data"
DEFAULT_PERSIST_DIRECTORY = "./chroma_db"
DEFAULT_COLLECTION_NAME = "studybuddy"
DEFAULT_INDEX_CHUNK_SIZE = 600
DEFAULT_INDEX_CHUNK_OVERLAP = 120
DEFAULT_MMR_FETCH_K = 20
DEFAULT_MMR_LAMBDA_MULT = 0.5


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


def _make_chroma_store(
    *,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    embeddings=None,
):
    """Open or create the persistent LangChain Chroma vector store."""
    try:
        from langchain_chroma import Chroma
    except ImportError as error:
        raise RuntimeError(
            "Vector storage needs langchain-chroma. "
            "Install the project requirements and try again."
        ) from error

    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)
    embedding_function = embeddings if embeddings is not None else get_embeddings()
    return Chroma(
        collection_name=collection_name,
        persist_directory=str(persist_path),
        embedding_function=embedding_function,
    )


def build_index(
    data_folder: str | Path = DEFAULT_DATA_FOLDER,
    *,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = DEFAULT_INDEX_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_INDEX_CHUNK_OVERLAP,
    embeddings=None,
):
    """Build or reuse the persistent Chroma index for StudyBuddy documents.

    If the named collection already contains documents, it is reused without
    re-embedding or adding duplicates. Otherwise documents are loaded with
    ``load_all(data_folder)``, split with ``split_docs()`` (preserving source
    and page metadata), embedded with ``get_embeddings()``, and persisted.
    """
    vector_store = _make_chroma_store(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embeddings=embeddings,
    )
    if vector_store._collection.count() > 0:
        return vector_store

    documents = load_all(data_folder)
    chunks = split_docs(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if chunks:
        vector_store.add_documents(chunks)
    return vector_store


def get_retriever(
    k: int = 4,
    search_type: str = "similarity",
    *,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    fetch_k: int = DEFAULT_MMR_FETCH_K,
    lambda_mult: float = DEFAULT_MMR_LAMBDA_MULT,
    embeddings=None,
):
    """Return a LangChain retriever backed by the persistent Chroma store.

    Supports ``search_type="similarity"`` (default) and ``search_type="mmr"``
    (Maximum Marginal Relevance).
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    normalized_search = search_type.strip().lower()
    if normalized_search not in {"similarity", "mmr"}:
        raise ValueError("search_type must be 'similarity' or 'mmr'.")

    search_kwargs: dict[str, object] = {"k": k}
    if normalized_search == "mmr":
        if isinstance(fetch_k, bool) or not isinstance(fetch_k, int) or fetch_k < k:
            raise ValueError("fetch_k must be an integer greater than or equal to k.")
        if isinstance(lambda_mult, bool) or not (0.0 <= float(lambda_mult) <= 1.0):
            raise ValueError("lambda_mult must be between 0.0 and 1.0.")
        search_kwargs["fetch_k"] = fetch_k
        search_kwargs["lambda_mult"] = float(lambda_mult)

    vector_store = _make_chroma_store(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embeddings=embeddings,
    )
    return vector_store.as_retriever(
        search_type=normalized_search,
        search_kwargs=search_kwargs,
    )
