# Resume Intelligence System: design

Status: approved 2026-12-29. Items marked **(call)** were proposed by Claude, not requested.

## Intent

Take-home submission for the Golden Owl AI intern assignment 01, v1.0. The system extracts
structured data from resumes and answers questions about candidates with citations. Reviewers run
it on a private test set and re-run the evaluation. Results on unseen data and the quality of the
evaluation and error analysis count more than features.

**Goals**
- The four `run.py` commands work exactly as the assignment states, on a machine without a GPU.
- All models run locally. API cost is zero.
- Every number in the report comes from `run.py eval` or a recorded experiment run.

**Non-goals:** languages other than English, web UI, chat history, user accounts, vector database, fine-tuning.

**Failure even if it works on our machine:** it does not run for the reviewer; it invents
citations; it is tuned to our own 20 resumes.

## Constraints

- Development machine: RTX 4050 with 6 GB VRAM, 16 GB RAM, about 5.8 GB free on F:, 25 GB on C:.
- Resumes arrive as PDFs that are usually text but sometimes images, and as JPG/PNG.
- Ground-truth labels must be made or checked by the candidate, by hand.

## Approaches

| | A. Text first (**chosen**) | B. Vision model reads each page |
|---|---|---|
| How | Text layer or OCR, then one small LLM | Page image straight to JSON |
| For | Exact text for citations, faster on CPU | Better on designed layouts |
| Against | Reading order can break on columns | Slow on CPU, can invent text |

A was chosen because most resumes are text PDFs. B is a Task 2 experiment on scanned files.

**Retrieval technique.** Vector search plus candidate profiles is the baseline. GraphRAG was considered
and rejected: resumes are separate documents with few links between them, the extracted JSON already
holds the useful relations, building a graph needs many more LLM calls on a small local model, and
graph summaries are harder to cite by page and quote.

## Models

| Job | Starting choice | Notes |
|---|---|---|
| Extraction and answers | Qwen3.5-4B Q4_K_M (2.7 GB) | Already on disk; thinking off |
| Smaller option | Qwen3.5-0.8B Q4_K_M (0.5 GB) | Already on disk; used if 4B is too slow on CPU |
| Embeddings | Qwen3-Embedding-0.6B Q8_0 (about 0.6 GB) | Runs on CPU |
| OCR | RapidOCR on ONNX Runtime, PP-OCRv6 small | CPU, bundled with the package, works offline |

These are starting points. The LLM is confirmed by measuring 4B against 0.8B on our labels.
Licenses are checked on the official model cards before submission.

## Structure

```text
run.py               argument parsing only: extract | index | ask | eval
resume.schema.json
job_description.md
src/load.py          file -> pages of ordered text
src/llm.py           starts llama-server, chat with JSON schema, embeddings
src/extract.py       pages -> validated resume JSON
src/index.py         chunks, embeddings, search
src/answer.py        question -> answer, citations, answerable
src/evaluate.py      metrics
data/resumes/        our dataset
labels/              ie_gold.json, qa_gold.jsonl
tests/
Dockerfile, .env.example, README.md, REPORT.md, AI_USAGE.md
.store/              generated: page text, index (git-ignored)
```

## How it works

### 1. Load: file to page text

The choice between text layer and OCR is made **per page**, since one PDF can mix both.

- Use the text layer when the page has at least 50 visible, non-space characters. **(call)**
- Otherwise render the page and run OCR. Invisible text, left by some scanner software, does not
  count as visible because its quality is unknown.
- JPG/PNG files are one page, number 1. Photo rotation metadata is applied first.
- With a GPU, the vision part of the chat model reads scans and larger pictures inside PDFs. OCR checks its numbers and
  gives the place of each line.
  A disagreement is shown in the extracted JSON and in the answer. Without a GPU, OCR reads alone.
- Text blocks and OCR boxes both go through one reading-order function that detects columns.
- A column must span at least 20% of the page, so right-aligned dates stay on their row. A narrower
  one counts only when it has text under its own heading, such as "Skills".
- Page text is saved in `.store/`, keyed by file hash, so later commands reuse it.

### 2. Extract: page text to JSON

- One LLM call per resume. `llama-server` constrains the output to `resume.schema.json`.
- A resume too long for the context is extracted page by page and the lists are merged.
- Email and phone are checked against the page text. A value that does not appear becomes `null`.
- Output is `<resume_id>.json`. `resume_id` is the filename without extension; if two files share
  that name, both get the extension added (`anna_pdf`, `anna_jpg`). **(call)**
- An extra `source` key holds the filename and hash, linking the JSON to its saved pages.
- An unreadable file still produces valid JSON with empty values and a logged error. The run goes on.

Nested fields:

| Key | Item fields |
|---|---|
| `education` | `institution`, `degree`, `field`, `start`, `end` |
| `experience` | `company`, `title`, `start`, `end`, `description` |
| `projects` | `name`, `description`, `technologies` |
| `certifications` | `name`, `issuer`, `date` |
| `skills` | plain strings |

Dates stay as written in the resume.

### 3. Index

- `--input` may be the raw folder, the extracted folder, or one holding both. Raw files not yet
  processed are extracted first. Extracted JSON finds its page text through `source`.
- One chunk per section, and per dated job inside a work section, each with `resume_id`, page and section.
  Text without known headings is cut into 200-word windows (the first baseline). See `experiments/README.md`.
- The candidate's name and the section are put in front of a chunk only when it is embedded, so its vector says whose
  experience it is. The stored text is unchanged, so citations quote the real page.
- Vectors are a NumPy array searched exhaustively. This is enough for hundreds of resumes.
- Each run replaces the previous index.

### 4. Ask

The model receives two things:
1. The top chunks for the question, or the whole resume when the question names a candidate.
2. A compact profile of every candidate from the extracted JSON (name, titles, skills, education).
   Questions such as "who knows Python?" need all candidates, not just the top chunks.

When the question names one or more candidates, chunk search covers only their resumes. If a name
matches several resumes, all of them are searched and the answer treats each person separately.
The model then gets the full page text of the named resumes instead of chunks, so nothing in them is
missed. If they do not all fit in the context, it gets their top chunks as before.

`job_description.md` is added when the question refers to the job, role or best fit. **(call)**

The model returns `answerable`, `answer`, and citations as `resume_id` plus quote. Code then
searches that resume's page text for the quote, allowing small OCR differences, and fills in the
page number and the exact text. The model often quotes the profile
instead of the resume; such a quote is traced to the resume lines behind it, but only if it really is in
that candidate's profile. All other quotes that are not found are dropped. An answer left with no
citation becomes `answerable: false`. **(call; its effect on correct answers is measured)**

Input lines need `id` and `question`. The assignment does not define this format, so a missing
`id` falls back to the line number.

## Running it

- `run.py` starts `llama-server` itself when needed and stops it on exit, so the reviewer types
  only the four commands. Setting `LLM_BASE_URL` uses a server that is already running.
- The Dockerfile builds on the llama.cpp server image, pinned to a version, and downloads the
  models at build time. CPU is the default and a build argument selects the CUDA image.
- `.store/` is a mounted volume so results survive between commands.
- CPU-only speed on 30 resumes is measured early. If 4B takes more than 60 minutes, 0.8B becomes
  the CPU default and the report states the quality difference. **(call)**

## Dataset and labels

- 20 or more synthetic or public sample resumes, no real people: about 8 text PDFs, 6 scanned PDFs
  and 6 images, across single-column, multi-column and designed layouts.
- At least 14 labeled for extraction: 10 for development and 4 held out. The held-out files are
  scored only at the end, to show whether we tuned too closely to our own data. **(call)**
- About 40 questions (the assignment requires 20; with 20, one answer moves a score by 5 points), including single, multi-candidate, comparison and job-fit questions, and
  at least 3 unanswerable ones.
- The candidate makes or checks every label by hand.

## Evaluation

`run.py eval` always repeats extraction, retrieval and answering on `data/resumes/`. It uses its own
index, so it does not touch the user's.

| Metric | How it is computed |
|---|---|
| Field precision, recall, F1 | Per field after normalizing case, spacing and punctuation. List items are matched one to one by key fields, with fuzzy text matching at a stated threshold |
| Recall@K, MRR | K = 1, 3, 5 against gold resume and page, on answerable questions |
| Answer correctness | All key facts listed in the gold label appear in the answer, and it picks the right person: see the README for the rule per question type |
| Citation accuracy | Share of citations whose resume and page match the gold label |
| Correct refusal rate | Share of unanswerable questions marked `answerable: false`; wrongly refused answerable questions are reported too |

Correctness uses key facts instead of an LLM judge, because a small local judge would itself need
validation. Metrics are also split by input type (text, scan, image).

## Task 2 experiments

Chosen after the baseline shows the weakest part. One change at a time, same baseline, with quality,
latency and cost. Candidates:

| Experiment | Reason to try it |
|---|---|
| Section-based chunks, 200-word windows when no headings are found | Paragraph grouping was best overall among 36 methods (arXiv 2603.06976) |
| `Name \| Section` prefix on the embedded text only | A middle chunk does not say whose it is. With strong retrievers, a free section prefix matched an LLM call per chunk (arXiv 2603.23533) |
| Reranker | Hybrid search plus reranking won on financial documents (arXiv 2604.01733) |
| Hybrid keyword and vector search | Exact terms such as certificate codes; can hurt when one side is much weaker (arXiv 2610.30612) |
| Vision model against OCR on scans | Designed layouts |

None of these papers tested resumes, so our own measurements decide. Only the abstracts were read.

## Tests

Small tests for logic that can silently go wrong: per-page OCR choice, column order, quote matching,
resume IDs, and each metric on a hand-computed example. One end-to-end run of all four commands
inside Docker without a GPU before submission.

## Build order

1. `load.py` and a few sample resumes
2. `llm.py`, `extract.py`, then the CPU speed check
3. `index.py`, `answer.py`
4. Dockerfile, with all four commands running
5. Full dataset and labels, `evaluate.py`, baseline numbers
6. Task 2 experiments, report, clean-machine test

## Left to the builder

Chunk size, number of chunks, prompts, fuzzy thresholds and context length, all set by measurement
on the development labels.
