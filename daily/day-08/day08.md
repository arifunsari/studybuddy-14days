# Day 08 – Load Your Documents and Summarise Them

## Work completed

- Added PDF and TXT loading with per-file error reporting and preserved source/page metadata.
- Integrated PDF, TXT, CSV, and webpage URL inputs into the existing Summarise My Notes screen, including multiple uploads.
- Added Stuff and hierarchical Map-Reduce summaries using the selected StudyBuddy model.
- Added Auto strategy selection using a conservative token estimate and configurable context budget.
- Added a native dashboard page for project files and safe PDF/TXT uploads.
- Integrated summaries with the existing session token ledger.

## Current app workflow

The dashboard accepts project PDF/TXT files, uploaded PDF/TXT/CSV files, or an
HTTP(S) webpage URL. Auto chooses Stuff when the source and estimated prompt fit
inside `STUDYBUDDY_CONTEXT_WINDOW_TOKENS` (default 4096); otherwise it chooses
Map-Reduce. Manually selected Stuff returns a clear error if the same estimate
does not fit. The estimate reserves prompt and output room because provider
tokenizers and context limits are not exposed consistently. No source text is
silently truncated. `load_all(folder)` remains available for batch loading only
the folder's PDF/TXT files.

## Experiment setup and actual results

The experiment used the configured local Ollama model `qwen3.5:4b`. Provider token metadata was available for every summary call. Times are wall-clock measurements from this machine, so they include local inference latency. The web source was Google for Developers' [Linear regression](https://developers.google.com/machine-learning/crash-course/linear-regression) page; it states that the page is under CC BY 4.0.

### PDF – Map-Reduce

- File: `data/linear_regression_quick_guide.pdf` (StudyBuddy-authored sample; topic reference is documented in `data/README.md`).
- LangChain Documents: **1**.
- Metadata: `producer=PyPDF`, `creator=PyPDF`, `total_pages=1`, `page=0`, `page_label=1`, source is the PDF path.
- Extracted text: **764 characters**.
- Map chunks: **2** using `chunk_size=500`, `chunk_overlap=50`.
- Elapsed: **53.78 seconds**.
- Provider-reported usage: **559 input + 191 output = 750 tokens**.
- Actual summary returned:

> **Note:** The input text contains two distinct sets of notes, but you requested one summary with specific formatting constraints per heading and a strict word count. I have synthesized the unique facts into a single coherent response meeting your 70-word limit.
>
> **Key Takeaways**  
> Supervised learning predicts values using loss functions to minimize errors.
>
> **Main Concepts**  
> Weights scale features while bias shifts final model predictions.
>
> **Important Points**  
> Gradient descent adjusts parameters by minimizing prediction errors.

### Web page – Stuff

- URL: `https://developers.google.com/machine-learning/crash-course/linear-regression`.
- LangChain Documents: **1**.
- Metadata: `source` is the page URL.
- Extracted text: **6,013 characters**.
- Stuff input window: **7,000 characters**.
- Elapsed: **37.14 seconds**.
- Provider-reported usage: **1,545 input + 71 output = 1,616 tokens**.
- Actual summary returned:

> **Key Takeaways**  
> Linear regression predicts labels using feature weights adjusted to minimize error via gradient descent.
>
> **Main Concepts**  
> The model equation $y' = b + \sum w_i x_i$ represents the relationship between features and labels.
>
> **Important Points**  
> Training updates bias and weights, while features remain fixed inputs for the prediction process.

### TXT

- File: `data/linear_regression_notes.txt`.
- LangChain Documents: **1**.
- Metadata: `source` is the TXT file path.
- Extracted text: **1,086 characters**.
- The challenge records loading and metadata for the TXT source; it did not run a summary for this file.

## Comparison

| Measure | PDF Map-Reduce | Web Stuff |
|---|---:|---:|
| Source chunks | 2 | 1 |
| Wall time | 53.78 s | 37.14 s |
| Provider tokens | 750 | 1,616 |
| Completeness | Returned the requested three sections and key facts; also added an unnecessary note about the notes containing two sets. | Returned all three requested sections with a compact explanation. |

Stuff used one model call and was faster for this small source. Map-Reduce issued map calls plus a reduce call, which increased latency, but bounds each request and scales to longer documents. The PDF had only two small chunks; these measurements do not establish performance on very large files.

## Re-run

From the repository root:

```bash
python daily/day-08/run_experiments.py
```

The experiment requires the selected provider to be configured. With Ollama, it uses the locally installed model and limits experiment generations to 150 tokens per call.
