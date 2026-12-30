"""Run the Day 9 chunk-size and local-embedding experiments."""

from __future__ import annotations

import sys
import argparse
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from studybuddy.kb import cosine_similarity, get_embeddings, split_docs
from studybuddy.loaders import load_all

SENTENCES = [
    "Machine learning allows computers to learn from data.",
    "Neural networks are used in deep learning.",
    "AI models can identify patterns in datasets.",
    "Cricket is a popular sport.",
    "Cooking requires combining ingredients.",
    "The solar system contains planets.",
]


def cut_boundaries(documents, chunk_size, overlap):
    """Count splitter-made chunk edges that do not fall after . ! or ?

    Page starts and ends are excluded. Unpunctuated headings and bullets are
    counted as cuts, so this overstates damage on slide-style text.
    """
    edges = cuts = 0
    for document in documents:
        text = document.page_content
        position = -1
        for chunk in split_docs([document], chunk_size, overlap):
            position = text.find(chunk.page_content, position + 1)
            end = position + len(chunk.page_content)
            for before, after in ((text[:position], text[position:]), (text[:end], text[end:])):
                if before.strip() and after.strip():
                    edges += 1
                    cuts += not before.rstrip().endswith((".", "!", "?"))
    return cuts, edges


def chunk_experiment(documents, tokenizer=None) -> None:
    print("## Experiment A: chunk-size comparison")
    pages = [len(d.page_content) for d in documents if d.page_content.strip()]
    print(f"Loaded Documents: {len(documents)} (non-empty: {len(pages)})")
    print(f"Page length: median={median(pages)}, max={max(pages)}, over 1000 chars={sum(n > 1000 for n in pages)}")
    for size in (300, 1000, 2000):
        overlap = size // 5
        chunks = split_docs(documents, size, overlap)
        lengths = [len(chunk.page_content) for chunk in chunks]
        cuts, edges = cut_boundaries(documents, size, overlap)
        print(
            f"\nchunk_size={size}, overlap={overlap}, chunks={len(chunks)}, "
            f"average={mean(lengths):.1f}, median={median(lengths)}, min={min(lengths)}, max={max(lengths)}"
        )
        print(f"mid-sentence edges: {cuts}/{edges}")
        print(f"chunk count with fixed overlap 200: {len(split_docs(documents, size, min(200, size - 1)))}")
        if tokenizer:
            over = sum(len(tokenizer(c.page_content, verbose=False)["input_ids"]) > 256 for c in chunks)
            print(f"chunks over the model's 256-token limit (truncated when embedded): {over}")
        longest = max(chunks, key=lambda c: len(c.page_content))
        source = Path(str(longest.metadata.get("source", "unknown"))).name
        print(f"sample (longest) [{source}, page={longest.metadata.get('page')}]")
        print(f"  starts: {longest.page_content[:100]!r}")
        print(f"  ends:   {longest.page_content[-100:]!r}")
        print(f"all chunk lengths: {lengths}")

    if tokenizer:
        print("\nToken-limit check (overlap = 20% of size):")
        for size in (500, 600, 700, 800):
            tokens = [
                len(tokenizer(c.page_content, verbose=False)["input_ids"])
                for c in split_docs(documents, size, size // 5)
            ]
            print(f"size={size}: chunks={len(tokens)}, max tokens={max(tokens)}, over 256={sum(t > 256 for t in tokens)}")


def embedding_experiment(embeddings) -> None:
    print("\n## Experiment B/C: local embeddings and cosine similarity")
    vectors = embeddings.embed_documents(SENTENCES)
    dimensions = len(vectors[0]) if vectors else 0
    print(f"Sentences: {len(SENTENCES)}")
    print(f"Model: sentence-transformers/all-MiniLM-L6-v2")
    print(f"Embedding dimensions: {dimensions}")
    print(f"Vector 1 preview (first 8 values): {[round(value, 5) for value in vectors[0][:8]]}")

    print("\n| Pair | Similarity | Sentence A | Sentence B |")
    print("|---|---:|---|---|")
    topic_pairs = []
    cross_topic_pairs = []
    other_pairs = []
    for left in range(len(SENTENCES)):
        for right in range(left + 1, len(SENTENCES)):
            score = cosine_similarity(vectors[left], vectors[right])
            print(
                f"| {left + 1}-{right + 1} | {score:.4f} | "
                f"{SENTENCES[left]} | {SENTENCES[right]} |"
            )
            if right < 3:
                topic_pairs.append(score)
            elif left < 3:
                cross_topic_pairs.append(score)
            else:
                other_pairs.append(score)

    print(f"\nMean AI/ML pair similarity: {mean(topic_pairs):.4f}")
    print(f"Mean AI/ML to other-topic similarity: {mean(cross_topic_pairs):.4f}")
    print(f"Mean other-topic pair similarity: {mean(other_pairs):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunks-only",
        action="store_true",
        help="run chunk statistics without initializing/download the embedding model",
    )
    parser.add_argument(
        "--model-path",
        help="local copy of all-MiniLM-L6-v2, for machines without Hugging Face access",
    )
    args = parser.parse_args()
    documents = load_all(ROOT / "data")
    embeddings = None
    if not args.chunks_only:
        embeddings = get_embeddings(args.model_path) if args.model_path else get_embeddings()
    # LangChain exposes no public tokenizer accessor.
    chunk_experiment(documents, embeddings._client.tokenizer if embeddings else None)
    if embeddings:
        embedding_experiment(embeddings)


if __name__ == "__main__":
    main()
