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

Download the three model files linked below into `MODEL_DIR`, then run the same `python run.py ...`
commands with that Python. On Windows without a GPU use Docker: the Windows llama.cpp build we tried
crashes at random when it runs the chat model on the CPU ([details](docs/speed-check.md)).

## Commands

| Command | Result |
|---|---|
| `python run.py extract --input <dir> --output <dir>` | One JSON file per resume, following [resume.schema.json](resume.schema.json). An unreadable file gives an empty record and does not stop the rest |
| `python run.py index --input <dir>` | Extracts the resumes if needed and builds the search index in `.store/` |
| `python run.py ask --questions <file.jsonl> --output <answers.jsonl>` | One answer per question, with checked quotes |

`python run.py eval` is not built yet.

A question line needs `id` and `question`. An answer line looks like this:

```json
{"id": "q1", "answer": "...", "citations": [{"resume_id": "maya", "page": 1, "quote": "..."}], "answerable": true}
```

If no quote can be found in the resumes, the answer is `"answerable": false`.

## Models

| Use | Model | Size | License |
|---|---|---|---|
| Extraction and answers | [Qwen3.5 4B, Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | 2.7 GB | Apache 2.0 |
| Faster option | [Qwen3.5 0.8B, Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) | 0.5 GB | Apache 2.0 |
| Search | [Qwen3 Embedding 0.6B, Q8_0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) | 0.6 GB | Apache 2.0 |
| OCR | PP-OCRv6 small, inside the `rapidocr` package | 0.03 GB | Apache 2.0 |

To use the faster option, add `-e CHAT_MODEL=Qwen3.5-0.8B-Q4_K_M.gguf`. It makes more mistakes.
All settings are in [.env.example](.env.example).

## Cost and speed

There is no cost per use. Measured in Docker on a laptop CPU (Intel Core 5 210H), offline, with
11 short fictional files of one or two pages:

| Step | Time |
|---|---|
| `extract`, 11 files (one of them broken) | 6 min 55 s, about 41 s per readable resume |
| `index`, after `extract` | 15 s |
| `ask`, 20 questions | 8 min 56 s, about 27 s per question |

Longer resumes take longer: a dense one-page resume took about 89 s on this CPU and 15 s on an
RTX 4050 laptop GPU without Docker.

## Tests

```bash
docker run --rm resume-intelligence python -m pytest            # quick, no models
docker run --rm resume-intelligence python -m pytest -m model   # with the real models
```

## More

- [Design](docs/superpowers/specs/2026-12-29-resume-intelligence-design.md)
- [Model speed check](docs/speed-check.md)
