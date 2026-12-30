# Resume Intelligence System Implementation Plan

> **For agentic workers:** implement one task at a time in the main session, test first, then commit. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local-model system that extracts structured data from English resumes and answers
questions about candidates with verified citations, through four `run.py` commands.

**Architecture:** Each file becomes ordered page text (text layer or OCR, chosen per page). One small
LLM behind `llama-server` turns page text into schema-valid JSON and answers questions from retrieved
chunks plus candidate profiles. Code, not the model, verifies quotes and assigns page numbers.

**Tech Stack:** Python 3.11, PyMuPDF, RapidOCR + ONNX Runtime, NumPy, RapidFuzz, jsonschema, pytest,
llama.cpp server.

**Spec:** `docs/superpowers/specs/2026-12-29-resume-intelligence-design.md`

## Global Constraints

- Commands must match the assignment exactly:
  - `python run.py extract --input <dir> --output <dir>`
  - `python run.py index --input <dir>`
  - `python run.py ask --questions <file.jsonl> --output <answers.jsonl>`
  - `python run.py eval --labels labels/ --output metrics.json`
- Everything works without a GPU. No paid API. English only.
- Answer line: `{"id", "answer", "citations": [{"resume_id", "page", "quote"}], "answerable"}`.
- Missing scalar is `null`; missing list is `[]`.
- Models, all Apache 2.0 on their official cards:

  | Use | Repository | File |
  |---|---|---|
  | Chat | `unsloth/Qwen3.5-4B-GGUF` | `Qwen3.5-4B-Q4_K_M.gguf` |
  | Small chat | `unsloth/Qwen3.5-0.8B-GGUF` | `Qwen3.5-0.8B-Q4_K_M.gguf` |
  | Embeddings | `Qwen/Qwen3-Embedding-0.6B-GGUF` | `Qwen3-Embedding-0.6B-Q8_0.gguf` |

- Pin exact versions in `requirements.txt`. No other runtime dependency without asking the user.
- New model downloads go to C:, not F:. Never commit models, `.env`, `.venv/` or `.store/`.
- No real person's resume. No metric is written by hand into the report.

## Review Focus

1. A PDF mixing text pages and image pages, or a scan with hidden text: each page is still read
   correctly (Task 1).
2. A corrupt, empty or password-protected file: valid empty JSON, and the other files continue (Task 3).
3. Uppercase extensions, spaces in names, unrelated files in the folder: resumes are found and the
   rest ignored (Task 1).
4. A question naming a candidate who does not exist: refused, not answered about someone else (Task 5).
5. Many more than 30 resumes: the profile list is cut to fit the context instead of crashing (Task 5).

## Shared formats

`labels/ie_gold.json`: `{"<resume_id>": {"split": "dev"|"test", "input_type": "text"|"scan"|"image", "fields": {...schema keys...}}}`

`labels/qa_gold.jsonl`: `{"id", "question", "type": "single"|"multi"|"comparison"|"job_fit"|"unanswerable", "answer", "key_facts": [["accepted wording", "alternative"]], "sources": [{"resume_id", "page"}], "answerable"}`

---

### Task 1: Load files into page text

**Files:** Create `requirements.txt`, `src/__init__.py`, `src/load.py`, `tests/test_load.py`; modify
`.gitignore` (add `.store/`, `models/`, `*.gguf`)

**Interfaces, produces:**
- `Box(x0: float, y0: float, x1: float, y1: float, text: str)`, `Page(number: int, text: str, method: str)`; `method` is `"text"` or `"ocr"`
- `LoadError(Exception)`
- `order_boxes(boxes: list[Box], page_width: float) -> list[Box]`
- `load_document(path: Path, store: Path) -> list[Page]`, cached at `store/pages/<sha256>.json`
- `file_sha256(path: Path) -> str`
- `list_resumes(folder: Path) -> dict[str, Path]`, sorted by ID

- [x] **Step 1:** Create `.venv`, install the stack, pin it in `requirements.txt` (PyMuPDF at 1.28.0,
  the version already used on this machine). Use the PP-OCRv6 models bundled
  with `rapidocr`: no download, works offline.
- [x] **Step 2:** Write failing tests. Fixtures are built in the test with PyMuPDF.

  | Test | Assertion |
  |---|---|
  | `test_two_columns_read_left_then_right` | full-width header, then all left lines, then all right lines |
  | `test_right_aligned_dates_stay_on_their_row` | `["Acme", "2020", "Beta", "2022"]` order is kept |
  | `test_mixed_pdf_routes_per_page` | methods are `["text", "ocr"]` and both texts are found |
  | `test_hidden_text_is_ignored` | a page image with invisible text (render mode 3) uses `"ocr"` |
  | `test_image_is_page_one` | a PNG gives one page with `number == 1` |
  | `test_corrupt_and_locked_files_raise` | `LoadError` for random bytes, empty file, encrypted PDF |
  | `test_list_resumes` | `"Anna B.PDF"`, `"x.pdf"`, `"x.jpg"`, `"notes.txt"` give IDs `Anna B`, `x_pdf`, `x_jpg` |
  | `test_second_load_uses_cache` | OCR is not called the second time |

- [x] **Step 3:** Run `pytest tests/test_load.py -v`. Expected: import failure.
- [x] **Step 4:** Implement `src/load.py`. Use the text layer when a page has at least 50 visible
  non-space characters, otherwise OCR at 200 DPI. Apply EXIF rotation to photos.
  `order_boxes` is a recursive cut: split at a vertical gap when each side has at least 3 lines and
  spans at least 20% of the region width; otherwise split at the largest horizontal gap; when neither
  applies, sort by row, then x.
- [x] **Step 5:** Run the tests. Expected: all pass.
- [x] **Step 6:** Commit `feat: read resumes into ordered page text`.

### Task 2: Local model client

**Files:** Create `src/llm.py`, `.env.example`, `tests/test_llm.py`

**Interfaces, produces:**
- `LLM()`, a context manager; servers start on first use and stop on exit
- `LLM.chat_json(system: str, user: str, schema: dict, max_tokens: int) -> dict`
- `LLM.embed(texts: list[str], query: bool = False) -> np.ndarray`, L2-normalized float32 rows
- `LLM.count_tokens(text: str) -> int`
- `LLMError(Exception)`

| Variable | Default |
|---|---|
| `LLM_BASE_URL`, `EMBED_BASE_URL` | empty: start our own server |
| `LLAMA_SERVER` | `llama-server` |
| `MODEL_DIR` | `models` |
| `CHAT_MODEL`, `EMBED_MODEL` | the 4B and embedding filenames above |
| `CTX_SIZE` | `8192` |

- [x] **Step 1:** Download the embedding model to `C:\Users\ASUS\.cache\resume-intelligence\models`,
  copy both chat models there from `F:\AI\models`, and set `MODEL_DIR` in a local `.env`. Real
  environment variables override `.env`.
- [x] **Step 2:** Write failing tests against a stub HTTP server: valid JSON is returned as a dict;
  truncated JSON is retried once, then raises `LLMError`; a missing model file raises `LLMError` naming
  the path; the server process is gone after the `with` block, including after an exception. Add one
  test marked `model` that does a real chat and checks that "Python developer" embeds closer to
  "software engineer" than to "pastry chef".
- [x] **Step 3:** Run `pytest tests/test_llm.py -v`. Expected: failure.
- [x] **Step 4:** Implement with `urllib` and `subprocess`. Chat: `--parallel 1`; each request sets
  temperature 0, seed 0 and thinking off. Embeddings: `--embeddings --pooling last --device none`. Choose a
  free port, bind to 127.0.0.1, wait for `/health` up to 180 s, and send server logs to
  `.store/logs/`. Queries get the instruction prefix given on the embedding model card.
- [x] **Step 5:** Run the tests, including `-m model`. Expected: all pass.
- [x] **Step 6:** Commit `feat: run local chat and embedding models`.

### Task 3: Extract command

**Files:** Create `resume.schema.json`, `src/extract.py`, `run.py`, `tests/test_extract.py`

**Interfaces**
- Consumes: Tasks 1 and 2
- Produces: `extract_resume(path: Path, llm: LLM, store: Path) -> dict`;
  `extract_dir(input: Path, output: Path, llm: LLM, store: Path) -> int`;
  `merge_records(records: list[dict]) -> dict`

- [x] **Step 1:** Write the schema: the eight required keys, the nested fields from the spec, and
  `source: {file, path, sha256}`. Nested values are string or null.
- [x] **Step 2:** Write failing tests with a fake `LLM`:

  | Test | Assertion |
  |---|---|
  | `test_output_matches_schema` | the written JSON validates |
  | `test_invented_email_and_phone_become_null` | values absent from page text are dropped |
  | `test_phone_matches_on_digits` | `(090) 123-4567` is kept when the page has `090 123 4567` |
  | `test_bad_file_does_not_stop_run` | one corrupt and one good file give two valid JSON files, the first empty |
  | `test_long_resume_is_split_by_page` | over budget, one call per page, lists merged without duplicates |

- [x] **Step 3:** Run them. Expected: failure.
- [x] **Step 4:** Implement. Cache records at `store/records/` keyed by file hash, model name and prompt
  hash. The prompt says to copy values as written and never guess. `run.py` holds argument parsing
  only and exits non-zero with a clear message when the input folder is missing.
- [x] **Step 5:** Run the tests, then a real `run.py extract` on three sample files: text PDF, scanned
  PDF, PNG. Expected: three valid JSON files that a manual read confirms.
- [x] **Step 6:** Commit `feat: extract resumes to JSON`.

### Task 4: CPU speed check

**Files:** Create `docs/speed-check.md`

- [x] **Step 1:** With `CUDA_VISIBLE_DEVICES=-1` and an empty store, time extraction of three resumes
  with the 4B model, then the 0.8B model. (Done with one resume run repeatedly, in Docker, plus LFM3.) Confirm in the server log that no GPU is used.
- [x] **Step 2:** Record seconds per resume, the projection for 30, and visible quality differences.
- [x] **Step 3:** Apply the spec rule: if 4B projects to more than 60 minutes for 30 resumes, 0.8B
  becomes the CPU default. **Show the user the numbers before continuing.**
- [x] **Step 4:** Commit `docs: record CPU speed check`.

### Task 5: Index and ask commands

**Files:** Create `src/index.py`, `src/answer.py`, `job_description.md` (draft for the user to rewrite),
`tests/test_index.py`, `tests/test_answer.py`; modify `run.py`

**Interfaces**
- Consumes: Tasks 1 to 3
- Produces:
  - `Chunk(resume_id: str, page: int, text: str)`
  - `chunk_pages(resume_id: str, pages: list[Page], size: int = 200, overlap: int = 40) -> list[Chunk]`, sizes in words
  - `build_index(input: Path, store: Path, llm: LLM) -> Index`, `load_index(store: Path) -> Index`
  - `Index.records: dict[str, dict]`, `Index.pages: dict[str, list[Page]]`
  - `Index.search(question: str, k: int, llm: LLM) -> list[Chunk]`, limited to named candidates if any
  - `Index.named_in(question: str) -> list[str]`, resume IDs whose candidate name is in the question
  - `find_quote(quote: str, pages: list[Page]) -> tuple[int, str] | None`
  - `answer_question(id: str, question: str, index: Index, llm: LLM) -> dict`

- [x] **Step 1:** Write failing index tests: chunks never cross pages; raw, extracted and mixed folders
  give the same resume IDs with no duplicates; a second build fully replaces the first; a missing page
  cache is rebuilt from `source.path`, and when that file is gone the resume is skipped with a warning.
- [x] **Step 2:** Write failing answer tests with a fake `LLM`:

  | Test | Assertion |
  |---|---|
  | `test_quote_found_despite_ocr_noise` | `"Senior Python Developer"` matches `"Senior Pyth0n Developer"` and returns the page's own text |
  | `test_short_quote_needs_exact_match` | `"Java"` does not match `"JavaScript"` |
  | `test_invented_quote_is_dropped` | the citation is removed and `answerable` becomes `false` |
  | `test_page_number_comes_from_code` | a quote on page 2 is cited as page 2 |
  | `test_unknown_candidate_is_refused` | model says unanswerable: `citations == []`, `answerable is False` |
  | `test_many_profiles_fit_context` | with 200 records the prompt stays under budget and keeps candidates from the top chunks |
  | `test_named_candidate_limits_search` | "What is Maya's phone?" returns only Maya's chunks, although another resume scores higher |
  | `test_same_name_searches_every_match` | two resumes named "Maya Lindqvist" both reach the prompt with their own `resume_id` |
  | `test_common_word_is_not_a_name` | a candidate called "Will Page" is not matched by "Who will need a second page?" |
  | `test_missing_id_uses_line_number` | the third line without `id` gets `"3"` |
  | `test_one_failed_question_still_writes_a_line` | after `LLMError` the output has one line per question |

- [x] **Step 3:** Run both files. Expected: failure.
- [x] **Step 4:** Implement. Search is a NumPy dot product with `k = 5`. `named_in`
  matches a full name in any letter case, or a single name part only when it is capitalized mid-sentence. The output schema limits
  `resume_id` to indexed IDs. Quotes under 12 characters need an exact whole-word match; longer ones
  use RapidFuzz partial matching at 90 or more. Refusals use the text "I cannot find this in the
  resumes." Add the job description when the question contains `job`, `role`, `position`, `fit`,
  `suitable` or `relevant` as a whole word.
- [x] **Step 5:** Run all tests, then ask five real questions, one of each type. Expected: citations
  that open to the right page, and a refusal for the unanswerable one.
- [x] **Step 6:** Commit `feat: index resumes and answer with verified citations`.

**Known weak spot from the manual check:** "Who has experience leading a team?" found one of three
candidates. Concept questions about everyone need labels in Task 7 and are a candidate for Task 9.

### Task 5b: Whole resume for a named candidate

Do this before the Task 9 baseline.

**Files:** Modify `src/answer.py`, `tests/test_answer.py`

- [x] **Step 1:** Write failing tests with a fake `LLM`:

  | Test | Assertion |
  |---|---|
  | `test_named_candidate_sends_whole_resume` | text outside the top 5 chunks reaches the prompt, with its page number |
  | `test_two_named_candidates_send_both_resumes` | both full resumes reach the prompt, each under its own `resume_id` |
  | `test_named_resumes_too_long_use_chunks` | over budget, the prompt holds their top chunks and stays under budget |
  | `test_no_name_still_uses_chunks` | a question without a name sends the top chunks as before |

- [x] **Step 2:** Run them. Expected: failure.
- [x] **Step 3:** Implement with `Index.named_in` and `Index.pages`. `Index.search` does not change, so
  Recall@K and MRR still measure the search itself.
- [x] **Step 4:** Run all tests, then ask one real question about a named candidate.
- [x] **Step 5:** Commit `feat: read the whole resume of a named candidate`.

"Fits" means at most half of the free context, so other candidates' profiles keep their room.

**Manual check:** on a normal two-page resume the top 5 chunks already cover everything, so answers
barely change. On a four-page resume (12 chunks), one of five answers improved and none got worse.
Still wrong either way: "What was Elena's first job?" picks a later job, a date-ordering mistake by the
model. Also seen: a citation for a same-named person who does not match the question. Label questions
like these in Task 7.

### Task 6: Docker

**Files:** Create `Dockerfile`, `.dockerignore`, `README.md`

- [x] **Step 1:** Write the Dockerfile from `ghcr.io/ggml-org/llama.cpp:server`, pinned by the digest
  current on build day, with build argument `BASE_IMAGE` for the CUDA variant. Install Python
  requirements, download models and OCR files at build time, and set `LLAMA_SERVER` and `MODEL_DIR`.
  Check that this image's `llama-server` accepts the Task 2 flags, since it differs from the local build.
- [x] **Step 2:** Write README setup and run commands, mounting input, output and a `.store` volume.
- [x] **Step 3:** Check free space on C:, then build and run `extract`, `index` and `ask` with
  `--network none` and no GPU. Expected: all succeed, proving nothing downloads at run time.
- [x] **Step 4:** Commit `build: package the system in Docker`.

**Result:** all three commands, the 71 regular tests and the real-model test pass in the image with
`--network none` on CPU. The image runs Python 3.14 (local tests use 3.11). The CUDA base image was
not tested. The README says so.

### Task 7: Dataset and labels

**Files:** Create `scripts/make_resumes.py`, `data/resumes/*`, `data/README.md`, `labels/*`,
`tests/test_labels.py`

- [x] **Step 1:** Generate fictional resumes with PyMuPDF in single-column, multi-column and designed
  layouts, varying section names, date styles, length and missing fields. Emails use `example.com`.
  Scans are rendered pages with slight rotation, blur and noise, saved as image-only PDFs.
- [ ] **Step 2 (user):** Print and photograph or scan at least 3, and add a few public sample templates
  whose license allows it. Target: 8 text PDFs, 6 scanned PDFs, 6 images. Record each origin in
  `data/README.md`.
- [ ] **Step 3 (user):** Rewrite `job_description.md`. Label at least 14 resumes (10 `dev`, 4 `test`) and
  about 40 questions (at least 3 unanswerable) by reading the files. Below 20 fails the assignment. Do not copy the system's
  output or the generator's source data.
- [x] **Step 4:** `tests/test_labels.py` asserts those counts, that every `resume_id` exists, that cited
  pages exist, and that gold fields validate against the schema.
- [x] **Step 5:** Commit `data: add labeled resume dataset`.

**Status:** Claude generated all 20 files and drafted 15 field labels and 44 questions at the user's
request, by reading the rendered pages. Steps 2 and 3 stay open: real scans or photos, public
samples, `job_description.md`, and checking every label (`scripts/label_sheet.py`, `"checked"`).
For Task 8: `eval` prints how many labels are unchecked, and comparison questions need more than
`key_facts` to be judged. `resume_14` (narrow sidebar scan) is already known to be read badly.

### Task 8: Eval command

**Files:** Create `src/evaluate.py`, `tests/test_evaluate.py`; modify `run.py`

**Interfaces, produces:**
- `score_fields(pred: dict, gold: dict) -> dict[str, tuple[int, int, int]]` (tp, fp, fn per field)
- `recall_at_k(ranked: list[tuple[str, int]], gold: set[tuple[str, int]], k: int) -> float`
- `reciprocal_rank(ranked: list[tuple[str, int]], gold: set[tuple[str, int]]) -> float`
- `answer_correct(answer: str, key_facts: list[list[str]]) -> bool`
- `run_eval(labels: Path, output: Path, split: str = "all") -> dict`

- [x] **Step 1:** Write failing tests with hand-computed values:
  - Gold skills `[Python, SQL, Go]`, predicted `[python, SQL, Java]`: `(2, 1, 1)`.
  - Two predictions of one gold job count as one true and one false positive.
  - Gold `null` with predicted `null` counts as nothing; a predicted value is a false positive.
  - Ranked `[a1, b1, c1]`, gold `{b1, d1}`: Recall@1 is 0, Recall@3 is 0.5, reciprocal rank is 0.5.
  - Key fact `[["5 years", "five years"]]` accepts "five years"; "15 years" is rejected.
- [x] **Step 2:** Run them. Expected: failure.
- [x] **Step 3:** Implement. Items match one to one at RapidFuzz 85 or more on: `institution`;
  `company` + `title`; project `name`; certification `name`. Matched items also report the share of
  other subfields that are correct. Recall@K uses K = 1, 3, 5 on distinct pages. Report citation
  accuracy, correct refusal rate, wrong refusal rate, latency, model names, and splits by input type
  and by `dev`/`test`. Use a fresh `.store/eval/`. The optional `--split dev` keeps held-out files
  unscored during development; the default scores everything.
- [x] **Step 4:** Run the tests, then `eval --split dev` twice. Expected: tests pass, and both runs give
  the same quality metrics.
- [x] **Step 5:** Commit `feat: evaluate extraction, retrieval and answers`.

**Added while building:** key facts alone passed wrong answers, so labels can list `choices` (right pick
first) and list answers may not name extra people. The first real run crashed because llama.cpp kept old
prompts in up to 8 GB of memory: that cache is now off, and a crashed server is restarted once per request.
CPU and GPU answers differ slightly, so report numbers from Docker on CPU.

### Task 9: Baseline and improvements

**Files:** Create `experiments/<name>.json` per run; modify the file each experiment changes

- [ ] **Step 1:** Save the dev baseline. List at least 5 failures with their cause: OCR, reading order,
  extraction, retrieval or answering.
- [x] **Step 2:** Name the weakest part with numbers. **Show the user and agree on two experiments** from:
  4B against 0.8B, section chunks, name and section prefix on embedded text, reranker, hybrid keyword
  and vector search, vision model on scans (`mmproj-F16.gguf` from the same repository). Before
  choosing the reranker, check that a Qwen3-Reranker-0.6B GGUF gives sensible scores in both our local
  `llama-server` and the Docker one; reports conflict.
- [x] **Step 3:** Run each as a single change against the same baseline. Record quality, latency and cost.
  Keep a change only if it helps, and record failures too.
- [x] **Step 4:** Commit `exp: <name>` per experiment.

**Result:** keyword search, then code-run filters: see `experiments/README.md`. Step 1 stays open until
the failure list has a cause for each item and the labels are checked.

### Task 10: Report and final check

**Files:** Create `REPORT.md` (max 4 pages), `AI_USAGE.md`; modify `README.md`

- [ ] **Step 1:** Run the full `eval` once, including the held-out resumes. Do not tune afterwards.
- [ ] **Step 2:** Write the report sections the assignment lists, taking every number from
  `metrics.json` or `experiments/`. The user reviews it and writes the AI-mistake example.
- [ ] **Step 3:** Clone into a new folder, follow only the README, and run all four commands in Docker
  without a GPU. Expected: all succeed and `metrics.json` matches the report.
- [ ] **Step 4:** Search the repository for secrets and personal data.
- [ ] **Step 5:** Commit `docs: add report`. The user makes the repository public or grants access, then
  replies to the email.
