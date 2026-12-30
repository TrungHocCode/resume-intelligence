# CPU speed check, 2026-12-29

**Question:** can a reviewer without a GPU run the system in reasonable time?
**Result:** yes, with Qwen3.5 4B, which stays the default. It is close enough to the 60-minute limit
that Qwen3.5 0.8B is kept as a documented faster option.

## Setup

- One made-up, one-page resume (4 jobs, 9 skills, 2 projects), extracted four times per model with
  the real prompt and schema. Times are the average of calls 2 to 4, so they exclude model loading.
- CPU: Intel Core 5 210H, 12 logical CPUs, in `ghcr.io/ggml-org/llama.cpp:server` build 13741
  (`sha256:f4f011fbe563d864a1cac994d9f12962c58ce6b2cc62eaf75da758a85e2fb6b2`), Docker limited to 7.6 GB.
- GPU: RTX 4050 Laptop 6 GB, Windows llama.cpp build 12532.

## Speed

| Model | CPU, per resume | CPU, 30 resumes (projected) | GPU, per resume | CPU memory |
|---|---|---|---|---|
| Qwen3.5 4B Q4_K_M | 88.9 s | 44 min | 14.8 s | 3.7 GB |
| LFM3 1.7B QAD-Q4_0 | 26.8 s | 13 min | 5.2 s | 1.1 GB |
| Qwen3.5 0.8B Q4_K_M | 18.9 s | 9 min | 4.5 s | 0.8 GB |

The projection covers extraction only, not OCR, indexing or questions. Longer resumes take longer.

## Mistakes on this resume (CPU run)

| Model | Mistakes |
|---|---|
| Qwen3.5 4B | Added 2 skills mentioned outside the skills list; left project technologies empty; repeated a single date as start and end |
| LFM3 1.7B | Returned whole skill lines as one skill; put full date ranges in both start and end |
| Qwen3.5 0.8B | Rewrote dates ("03/2022" became "2022-03"); invented project technologies |

One resume is not an accuracy measurement. The labeled dataset decides that later.

## Decisions

- Qwen3.5 4B stays the default: under the 60-minute limit and no invented facts here.
- LFM3 is not used: its license bars commercial use by companies with 10 million USD or more in yearly
  revenue, and it splits fields poorly.

## Known problem: Windows without a GPU

The Windows llama.cpp build 12532 crashes at random (`0xc0000005`) when a chat model runs on the CPU,
with or without a JSON schema and even with one thread. The Docker image did not crash in 12 requests.
Embeddings on the Windows CPU ran 288 chunks without a crash, at about 0.84 s per chunk.
Reviewers without a GPU should use Docker.

## Answer time: useless quotes (2026-12-30)

Answers were slow because the model copied quotes that proved nothing: for a question with no answer it
wrote up to 20, which code then threw away. Five fixes were compared on the 33 development questions,
RTX 4050, same index. The labels were still unchecked drafts.

| Version | Mean s | Correct (of 27) | Refused (of 6) | Verdict |
|---|---|---|---|---|
| Before | 5.6 | 24 | 6 | |
| "Cite only resumes that prove the answer" | 4.0 | 23 | 5 | lost a refusal |
| Decide `answerable` before citing | 4.0 | 23 | 5 | invented a phone number |
| Both of the above | 4.1 | 23 | 5 | invented a phone number |
| At most 8 quotes | 3.8 | 23 | 6 | list answers lost people |
| **Cite only proof, or an empty list and refuse** | 4.4 | 23 | 6 | **chosen** |
| Chosen, at most 10 quotes | 3.4 | 23 | 6 | list answers lost people |

The question lost by the chosen version is q28: it names the right two people, then adds that a third
uses another tool, which the scoring rule counts as an extra person. In Docker on the CPU the chosen
version scores 24 of 27 and 6 of 6, the same as before. Citation accuracy did not improve.
