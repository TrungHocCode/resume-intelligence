# Resume Intelligence System

Reads resumes (PDF, JPG, PNG; scanned or not), extracts structured JSON, and answers recruiters'
questions with quotes checked against the resume text. Every model runs on your machine: no API key,
no data leaves it, and no GPU is needed. English resumes only.

## Quick start with Docker

Needs Docker with about 8 GB of memory and 15 GB of free disk. The build downloads about 4 GB; after
that everything works offline.

```bash
docker build -t resume-intelligence .
```

Put the resumes in `data/resumes/` and the questions in `data/questions.jsonl`, then:

```bash
docker run --rm -v "$PWD/data:/data" -v resume-store:/resume/.store resume-intelligence \
  python run.py extract --input /data/resumes --output /data/output

docker run --rm -v "$PWD/data:/data" -v resume-store:/resume/.store resume-intelligence \
  python run.py index --input /data/resumes

docker run --rm -v "$PWD/data:/data" -v resume-store:/resume/.store resume-intelligence \
  python run.py ask --questions /data/questions.jsonl --output /data/answers.jsonl
```

To type questions instead of using a file, run `chat` after `index`:

```bash
docker run --rm -it -v resume-store:/resume/.store resume-intelligence python run.py chat
```

In PowerShell, put each command on one line and use `${PWD}` instead of `$PWD`. The `resume-store`
volume keeps the index and finished work between commands, so keep it in every command. For job-fit
questions, add `-v "$PWD/job_description.md:/resume/job_description.md"` to use your own job
description.

**NVIDIA GPU (not tested in Docker):** build with the `BASE_IMAGE` shown at the top of the
[Dockerfile](Dockerfile), and add `--gpus all` to each `docker run`.

## Setup without Docker

Needs Python 3.11 and [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) (`llama-server`).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip
cp .env.example .env                           # then set LLAMA_SERVER and MODEL_DIR
```

Download the chat, search and, for a GPU, image model files linked below into `MODEL_DIR`, then run the same `python run.py ...`
commands with that Python. On Windows without a GPU use Docker: the Windows llama.cpp build we tried
crashes at random when it runs the chat model on the CPU ([details](docs/speed-check.md)).

## Commands

| Command | Result |
|---|---|
| `python run.py extract --input <dir> --output <dir>` | One JSON file per resume, following [resume.schema.json](resume.schema.json). An unreadable file gives an empty record and does not stop the rest |
| `python run.py index --input <dir>` | Extracts the resumes if needed and builds the search index in `.store/` |
| `python run.py ask --questions <file.jsonl> --output <answers.jsonl>` | One answer per question, with checked quotes |
| `python run.py chat` | Type questions in the terminal and read answers with their resume, page and quote. Needs `index` first. It does not remember earlier questions, so name the candidate each time |
| `python run.py eval --labels labels/ --output metrics.json` | Runs the whole system on `data/resumes/` and scores it against the labels. Use `--labels labels/finance --resumes data/finance` for the finance set |

A question line needs `id` and `question`. An answer line looks like this:

```json
{"id": "q1", "answer": "...", "citations": [{"resume_id": "maya", "page": 1, "quote": "..."}], "answerable": true}
```

If no quote can be found in the resumes, the answer is `"answerable": false`.

Questions that count or compare numbers ("How many have a GPA above 3.0?", "Who graduated after 2018?")
are answered by code: the model only turns the question into a filter, and the answer shows that filter
so you can check it. Filters cover GPA, years of work, certifications, graduation year, degree level,
skills, school or field, and current job title. Such an answer can have no quote when it reports an
absence ("None of the 20 resumes match"). Years of work are counted up to today.

## Models

| Use | Model | Size | License |
|---|---|---|---|
| Extraction and answers | [Qwen3.5 4B, Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | 2.7 GB | Apache 2.0 |
| Faster option | [Qwen3.5 0.8B, Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) | 0.5 GB | Apache 2.0 |
| Search | [Qwen3 Embedding 0.6B, Q8_0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) | 0.6 GB | Apache 2.0 |
| Scans and pictures, with a GPU only | [Image part of Qwen3.5 4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) (`mmproj-F16.gguf`, saved as `Qwen3.5-4B-mmproj-F16.gguf`) | 0.7 GB | Apache 2.0 |
| OCR | PP-OCRv6 small, inside the `rapidocr` package | 0.03 GB | Apache 2.0 |

**Scans and pictures inside PDFs.** With a GPU, the 4B model reads the image and OCR checks its numbers. OCR also gives the place of each
line, because the model tends to move dates away from their job. The model is far
better at accents, but it can write a wrong year that looks right. When the two disagree, `extract` names the numbers
(`source.numbers_to_check` in the JSON) and an answer that uses one ends with "Check the original". Single digits and wrong words
are not checked. Without a GPU, with the 0.8B model, or in Docker, OCR reads alone and Vietnamese accents are often lost.

To use the faster option, add `-e CHAT_MODEL=Qwen3.5-0.8B-Q4_K_M.gguf`. It makes more mistakes.
All settings are in [.env.example](.env.example).

## Evaluation

```bash
docker run --rm -v "$PWD/data:/data" -v resume-store:/resume/.store resume-intelligence \
  python run.py eval --labels labels/ --output /data/metrics.json
```

It always reads, indexes and answers everything again, in its own store. `--split dev` leaves the
held-out resumes, and every question about them, unscored. Each answer and record is saved next to its
label in `.store/eval/details.json`. With `--split dev` it took 57 minutes in Docker on the laptop CPU
below, and 7 minutes on its GPU without Docker; the full set took 11 minutes on the GPU. Repeated runs on the GPU gave
the same scores, but outputs depend slightly on the request before them. Set `REUSE_PROMPT=off` to compare two versions
fairly. CPU and GPU word some answers differently, so compare scores only between runs on
the same setup. No LLM judge is used; the rules are:

| Metric | How it is computed |
|---|---|
| Extraction precision, recall, F1 | Counted per field over all labeled resumes. Case, spacing and punctuation are ignored. Name, email and phone must be equal. A list item is right if its key is at least 85% similar (RapidFuzz `ratio`): `institution`, `company` and `title`, project `name`, certification `name`, or the skill itself. Each item matches once |
| `other_subfields_correct` | For matched items, the share of their other values that are right. Dates must be equal, the rest at least 85% similar |
| Recall@1, 3, 5 and MRR | Ranking of different resume pages against the labeled pages, on answerable questions. `system` includes keyword search and the filter on candidate names, `vector_only` uses neither. A question with more labeled pages than K cannot reach 1 |
| `evidence_found` | Share of labeled proofs that are inside the pieces sent to the model, for questions whose label has an `evidence` text |
| Answer correctness | Share of answerable questions whose answer has every key fact and picks right. For questions with several candidates, no other candidate may be named. For comparisons and job fit, the right one must be named first |
| Citation accuracy | Share of all citations that point to a labeled page. Also given as an average per question, so one long answer cannot dominate |
| Correct refusal rate | Share of unanswerable questions that are refused. A crash does not count as a refusal |
| Wrong refusal rate | Share of answerable questions that are refused |

**Known limits:** the answer rules cannot see a wrong statement next to a right fact, and they judge
"X has 3, but Y has 6" wrong when Y is right. A citation of another page that also proves the answer
counts as wrong. The labels are drafts until a person has checked them, and the command says how many
are left.

## Cost and speed

There is no cost per use. Measured in Docker on a laptop CPU (Intel Core 5 210H), offline, with
the 20 fictional resumes in `data/resumes` and one broken PDF:

| Step | Time |
|---|---|
| `extract`, 21 files (one of them broken) | 17 min 38 s, about 53 s per readable resume |
| `index`, after `extract` | 36 s |
| `ask`, 8 questions | 5 min 50 s, about 44 s per question with start-up |
| `eval --split dev`, 20 resumes and 60 questions | 57 min 19 s; 52 s per resume and 39 s per question, without start-up |

Longer resumes take longer: a dense one-page resume took about 89 s on this CPU and 15 s on an
RTX 4050 laptop GPU without Docker.

## Tests

```bash
docker run --rm resume-intelligence python -m pytest            # quick, no models
docker run --rm resume-intelligence python -m pytest -m model   # with the real models
```

## More

- [Report](REPORT.md): results, experiments, failures and limits
- [How AI was used](AI_USAGE.md)
- [Design](docs/superpowers/specs/2026-12-29-resume-intelligence-design.md)
- [Experiments](experiments/README.md)
- [Model speed check](docs/speed-check.md)
