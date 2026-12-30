# Day 09: Text Splitting and Embeddings

## Why chunking

An embedding model turns one input into one fixed-size vector. A long input mixes
several topics into that vector, and anything past the model's input limit is
dropped. Chunking produces smaller units that can be embedded and compared.

## RecursiveCharacterTextSplitter

`split_docs(docs, chunk_size=1000, chunk_overlap=200)` in `studybuddy/kb.py`
tries to split on paragraphs, then lines, then words, then characters. It has no
sentence separator, so it can cut mid-sentence. Each chunk keeps its source
document's metadata. It splits each document (each PDF page) separately.

- **Chunk size:** maximum characters per chunk (characters, not tokens).
- **Overlap:** text repeated between neighbouring chunks, up to this many
  characters, so context at a boundary is not lost.

## Embeddings and cosine similarity

`get_embeddings()` returns a cached `HuggingFaceEmbeddings` for
`sentence-transformers/all-MiniLM-L6-v2`, running on CPU. It outputs 384
normalised values and reads at most 256 tokens per input.

Cosine similarity is `dot(a, b) / (norm(a) * norm(b))`. It compares direction,
from -1 to 1. It is not a probability.

## Experiment A: chunk size

Input: `load_all("data")`, 78 documents, 62 with text. Median page length is
139.5 characters and only 2 pages exceed 1000. Overlap is 20% of chunk size.

| Size / overlap | Chunks | Average length | Median | Min | Max | Mid-sentence edges | Chunks over 256 tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 300 / 60 | 96 | 170.7 | 161.5 | 14 | 300 | 55 of 68 | 0 |
| 1000 / 200 | 64 | 248.1 | 148.0 | 14 | 987 | 3 of 4 | 3 |
| 2000 / 400 | 62 | 249.9 | 139.5 | 14 | 1283 | 0 of 0 | 3 |

With overlap fixed at 200, size 300 gives 119 chunks; the other counts do not
change. "Mid-sentence edges" counts splitter-made edges not preceded by `.`, `!`
or `?`. Unpunctuated slide bullets are counted too, so it overstates damage.
All chunk lengths and sample chunks are in `experiment_output.txt`.

## Selected chunk size: 600 characters, 120 overlap

- 1000 and 2000 both produce 3 chunks longer than 256 tokens. Their tails do not
  affect the embedding.
- 600 produced no truncated chunk (70 chunks, maximum 253 tokens). 700 already
  truncated one.
- 300 fragments the text much more (96 chunks).

The margin is small and applies to this data only: new documents need the token
check again. `split_docs` keeps the required default of 1000/200, so pass
`chunk_size=600, chunk_overlap=120` when embedding.

## Experiment B: six sentences, 15 pairs

| Pair | Similarity | Sentence A | Sentence B |
|---|---:|---|---|
| 1-2 | 0.5623 | Machine learning allows computers to learn from data. | Neural networks are used in deep learning. |
| 1-3 | 0.5918 | Machine learning allows computers to learn from data. | AI models can identify patterns in datasets. |
| 1-4 | 0.1243 | Machine learning allows computers to learn from data. | Cricket is a popular sport. |
| 1-5 | 0.0839 | Machine learning allows computers to learn from data. | Cooking requires combining ingredients. |
| 1-6 | 0.2271 | Machine learning allows computers to learn from data. | The solar system contains planets. |
| 2-3 | 0.4496 | Neural networks are used in deep learning. | AI models can identify patterns in datasets. |
| 2-4 | 0.0222 | Neural networks are used in deep learning. | Cricket is a popular sport. |
| 2-5 | 0.0807 | Neural networks are used in deep learning. | Cooking requires combining ingredients. |
| 2-6 | 0.1311 | Neural networks are used in deep learning. | The solar system contains planets. |
| 3-4 | 0.0956 | AI models can identify patterns in datasets. | Cricket is a popular sport. |
| 3-5 | 0.0433 | AI models can identify patterns in datasets. | Cooking requires combining ingredients. |
| 3-6 | 0.1331 | AI models can identify patterns in datasets. | The solar system contains planets. |
| 4-5 | 0.0212 | Cricket is a popular sport. | Cooking requires combining ingredients. |
| 4-6 | 0.1368 | Cricket is a popular sport. | The solar system contains planets. |
| 5-6 | 0.0081 | Cooking requires combining ingredients. | The solar system contains planets. |

| Group | Mean similarity |
|---|---:|
| AI/ML with AI/ML | 0.5346 |
| AI/ML with unrelated | 0.1046 |
| Unrelated with unrelated | 0.0554 |

**Surprising pair:** 1-6 (machine learning and the solar system) scores 0.2271,
the highest of all pairs outside the AI/ML group. The score alone does not show
why. All AI/ML pairs (0.4496 and above) still rank above every other pair.

## Run it

```bash
python daily/day-09/run_experiments.py
```

On a machine without Hugging Face access, add `--model-path <local model folder>`.

The recorded run used a local copy built from the fp16 weights in the npm package
`@lat.md/embed-minilm-fp16@0.1.1` (converted to float32, mean pooling,
normalisation, 256-token limit), not a Hugging Face download. Scores from the
official download may differ slightly; rerun the script to confirm.
