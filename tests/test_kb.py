import pytest
from langchain_core.documents import Document

import studybuddy.kb as kb
from studybuddy.kb import cosine_similarity, get_embeddings, split_docs


def test_split_docs_splits_a_document_and_preserves_metadata():
    source = Document(
        page_content="Neural networks learn patterns. " * 12,
        metadata={"source": "notes.txt", "page": 2},
    )

    chunks = split_docs([source], chunk_size=80, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 80 for chunk in chunks)
    assert all(chunk.metadata == source.metadata for chunk in chunks)


def test_split_docs_handles_multiple_and_empty_documents():
    docs = [
        Document(page_content="A useful sentence. " * 8, metadata={"source": "a.txt"}),
        Document(page_content="   ", metadata={"source": "empty.txt"}),
        Document(page_content="Another useful sentence. " * 8, metadata={"source": "b.txt"}),
    ]

    chunks = split_docs(docs, chunk_size=70, chunk_overlap=10)

    assert len(chunks) > 2
    assert {chunk.metadata["source"] for chunk in chunks} == {"a.txt", "b.txt"}
    assert split_docs([]) == []
    assert split_docs([Document(page_content=" \n ")]) == []


@pytest.mark.parametrize(
    "chunk_size, chunk_overlap",
    [(0, 0), (-1, 0), (10, 10), (10, 11), (10, -1), (True, 0)],
)
def test_split_docs_rejects_invalid_sizes(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        split_docs([Document(page_content="Some content")], chunk_size, chunk_overlap)


def test_split_docs_rejects_non_documents():
    with pytest.raises(TypeError, match="Document objects"):
        split_docs(["not a document"])


@pytest.fixture
def fresh_cache():
    kb._load_embeddings.cache_clear()
    yield
    kb._load_embeddings.cache_clear()


def test_get_embeddings_loads_default_model_once(monkeypatch, fresh_cache):
    calls = []
    monkeypatch.setattr(kb, "_make_embedding_model", lambda name: calls.append(name) or object())

    first = get_embeddings()
    assert get_embeddings(kb.DEFAULT_EMBEDDING_MODEL) is first
    assert get_embeddings(model_name=f" {kb.DEFAULT_EMBEDDING_MODEL} ") is first
    assert calls == [kb.DEFAULT_EMBEDDING_MODEL]


def test_get_embeddings_wraps_load_errors_and_retries(monkeypatch, fresh_cache):
    calls = []

    def fail(name):
        calls.append(name)
        raise OSError("offline")

    monkeypatch.setattr(kb, "_make_embedding_model", fail)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Could not initialize"):
            get_embeddings()
    assert len(calls) == 2


def test_embedding_model_is_configured_for_normalized_cpu_output(monkeypatch):
    class FakeEmbeddings:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    import langchain_huggingface

    monkeypatch.setattr(langchain_huggingface, "HuggingFaceEmbeddings", FakeEmbeddings)
    model = kb._make_embedding_model(kb.DEFAULT_EMBEDDING_MODEL)

    assert model.kwargs == {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "model_kwargs": {"device": "cpu"},
        "encode_kwargs": {"normalize_embeddings": True},
    }


@pytest.mark.parametrize(
    "a, b, expected",
    [([1, 2], [1, 2], 1.0), ([1, 0], [0, 1], 0.0), ([1, 0], [-1, 0], -1.0), ([1, 0], [1, 1], 2**-0.5)],
)
def test_cosine_similarity_known_values(a, b, expected):
    assert cosine_similarity(a, b) == pytest.approx(expected)


def test_cosine_similarity_ranks_related_vector_above_unrelated_vector():
    anchor = [1.0, 0.0, 0.0]
    related = [0.9, 0.1, 0.0]
    unrelated = [0.0, 0.0, 1.0]

    assert cosine_similarity(anchor, related) > cosine_similarity(anchor, unrelated)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([], []) == 0.0


def test_cosine_similarity_rejects_incompatible_vectors():
    with pytest.raises(ValueError, match="same dimensions"):
        cosine_similarity([1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="one-dimensional"):
        cosine_similarity([[1, 2]], [[1, 2]])


class _FakeCollection:
    def __init__(self, initial_count=0):
        self._count = initial_count

    def count(self):
        return self._count


class _FakeChromaStore:
    def __init__(self, initial_count=0):
        self._collection = _FakeCollection(initial_count)
        self.added_documents = []
        self.retriever_calls = []

    def add_documents(self, docs):
        self.added_documents.extend(docs)
        self._collection._count += len(docs)

    def as_retriever(self, search_type="similarity", search_kwargs=None):
        self.retriever_calls.append((search_type, search_kwargs))
        return {"search_type": search_type, "search_kwargs": search_kwargs}


def test_build_index_adds_documents_when_empty_and_skips_when_populated(monkeypatch, tmp_path):
    store = _FakeChromaStore(initial_count=0)
    monkeypatch.setattr(kb, "_make_chroma_store", lambda **kwargs: store)

    docs = [
        Document(
            page_content="Embeddings represent text as vectors. " * 5,
            metadata={"source": "data/sample.pdf", "page": 3},
        )
    ]
    load_calls = []
    monkeypatch.setattr(kb, "load_all", lambda folder: load_calls.append(folder) or docs)

    first = kb.build_index("data", persist_directory=tmp_path / "chroma_db")
    assert first is store
    assert load_calls == ["data"]
    assert len(store.added_documents) >= 1
    assert all(chunk.metadata["source"] == "data/sample.pdf" for chunk in store.added_documents)
    assert all(chunk.metadata["page"] == 3 for chunk in store.added_documents)

    second = kb.build_index("data", persist_directory=tmp_path / "chroma_db")
    assert second is store
    # Should NOT reload or add duplicates on second run
    assert load_calls == ["data"]
    assert len(store.added_documents) >= 1
    assert store._collection.count() == len(store.added_documents)


def test_get_retriever_supports_similarity_and_mmr(monkeypatch):
    store = _FakeChromaStore(initial_count=5)
    monkeypatch.setattr(kb, "_make_chroma_store", lambda **kwargs: store)

    sim = kb.get_retriever(k=4, search_type="similarity")
    assert sim == {"search_type": "similarity", "search_kwargs": {"k": 4}}

    mmr = kb.get_retriever(k=3, search_type="mmr", fetch_k=15, lambda_mult=0.6)
    assert mmr == {
        "search_type": "mmr",
        "search_kwargs": {"k": 3, "fetch_k": 15, "lambda_mult": 0.6},
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 0},
        {"k": -1},
        {"k": True},
        {"search_type": "invalid"},
        {"k": 5, "search_type": "mmr", "fetch_k": 3},
        {"k": 3, "search_type": "mmr", "lambda_mult": 1.5},
    ],
)
def test_get_retriever_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        kb.get_retriever(**kwargs)
