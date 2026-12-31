# Report: Resume Intelligence System

> **Status, 2026-12-31: final scores.** Four resumes and the 15 questions about them were held out and scored once, at the end. Nothing was
> changed afterwards. I checked a random sample of the labels; the rest were checked only by AI (section 3).

## 1. Architecture

```text
PDF / JPG / PNG
  read     text layer when a page has one; otherwise a vision model gives the words, OCR gives their
           place on the page and checks the numbers (without a GPU: OCR alone)
  extract  Qwen3.5 4B writes JSON; the server forces it to follow resume.schema.json
  index    one piece per section and per job -> vector and keyword index, plus a short profile per person

Question
  filter?  "how many...", "GPA above 3.5": the model names a filter, code applies it and counts
  search   vectors + BM25, merged by rank -> best 15 pieces (about 1,000 words at most) + profiles
           a named candidate: that person's whole resume instead
  answer   the model answers with quotes -> code looks up every quote in the resume
           no quote found -> "I cannot find this in the resumes"
```

Everything runs on the user's machine through llama.cpp. **Cost: USD 0**, for 30 resumes or any other number.

## 2. Choices and why

| Choice | Why |
|---|---|
| Local models only | They cost nothing per use, unlike an API. Candidates' personal data stays on our machine. The model can later be tuned for resumes, which is not done yet. The price is a small model and slow CPU runs |
| Qwen3.5 4B (Q4_K_M) | Fits a 6 GB GPU. A dense resume took 89 s on a laptop CPU, so 30 take about 44 minutes (projected). The 0.8B version was 4.7 times faster but rewrote dates and invented project technologies. LFM3 1.7B put whole skill lines into one skill, and its license limits commercial use. This was one resume, not an accuracy test |
| Text layer first, images second | The text layer is exact, which quotes need, and costs no model time |
| Code finds the page of each quote | The model cannot invent a quote: one that is not in the resume is dropped |
| NumPy instead of a vector database | 20 resumes give under 200 vectors, so comparing all of them is instant |
| No graph RAG | Resumes have few links between them, the JSON already holds the useful ones, and building a graph needs many more model calls |
| No reranker | Not tried. Search is not the weakest part: of the eight wrong answers in section 6, one is a search failure and one is partly |
| No LLM judge | A small local judge would need its own validation. Answers are scored by fixed rules instead |

## 3. Dataset and labels

| Set | Resumes | Labeled | Questions | Use |
|---|---|---|---|---|
| First set | 20: 8 text PDFs, 6 scans, 6 images | 15 (11 development, 4 held out) | 75 (60 development, 15 held out), 9 without an answer | All scores |
| Finance | 8: 7 text PDFs, 1 scan, LaTeX style | 8, all development | 30, 4 without an answer | Second field and format |
| Vietnamese | 5 images | None, only the true text | None | OCR against vision model |

**Collected:** all resumes are fictional and were written with AI help. Scripts in `scripts/` print them with one, two and designed
columns. Scans and photos are simulated (tilt, blur, noise, shadow, JPEG); none was printed and scanned. They include
two people with the same name, a missing phone, a student without a job and an email broken over two lines.

**Labeled:** Claude drafted the labels from the rendered pages, not from the system's output. It later compared all 23 labeled resumes
and 105 questions with the source texts and corrected one ambiguous question. That is a second look by the same AI,
not an independent check. **I then checked a random sample** of 3 resumes and 10 questions, with each resume next to its label, and found no mistake. These
13 say `"checked": true`; **the other 20 resumes and 95 questions were not checked by a person**. The rules are in [data/README.md](data/README.md).

## 4. Evaluation

**How each metric is computed**

- **Extraction F1:** each field is compared after removing case, spacing and punctuation. Name, email and phone must be equal. A list
  item counts when its key (such as company and title) is at least 85% similar. Precision and recall count over all resumes.
- **Recall@K, MRR:** ranking of resume pages against the labeled pages, on answerable questions.
- **Answer correctness:** every key fact must be in the answer, and no wrong candidate may be named. For comparisons and
  job fit, the right person must come first.
- **Citation accuracy:** share of all citations that point to a labeled page.
- **Correct refusal rate:** share of unanswerable questions that are refused. Wrong refusals are counted on answerable ones.

**Results** (current version, RTX 4050 laptop GPU)

| Metric | **First set, held out** | First set, development | First set, all | Finance, development |
|---|---|---|---|---|
| Extraction precision / recall / **F1** | 0.969 / 0.939 / **0.954** | 0.971 / 0.988 / **0.980** | 0.970 / 0.975 / **0.973** | 0.970 / 0.977 / **0.974** |
| Work experience / projects, F1 | 0.923 / 0.333 | 0.957 / 1.000 | 0.944 / 0.857 | 0.865 / 1.000 |
| Recall at 1 / 3 / 5 | 0.291 / 0.770 / 0.861 | 0.786 / 0.928 / 0.932 | 0.674 / 0.892 / 0.916 | 0.696 / 0.926 / 0.981 |
| MRR | 0.778 | 0.914 | 0.883 | 0.897 |
| **Correct answers** | **12 of 15 (0.800)** | **46 of 51 (0.902)** | **58 of 66 (0.879)** | **26 of 26 (1.000)** |
| Citation accuracy | 0.932 | 0.860 | 0.885 | 1.000 |
| Correct / wrong refusals | none asked / 0 of 15 | 9 of 9 / 3 of 51 | 9 of 9 / 3 of 66 | 4 of 4 / 0 of 26 |

**Held-out scores are lower, as expected on new data.** With 15 questions, one answer is worth 7 points. Recall@1 cannot be high there: most of these
questions need several resumes, and one needs all 20. By type, all questions: single 20/20, comparison 4/5, counting 8/8, job fit 2/2,
multi-candidate 24/31. F1 on text PDFs, scans and images: 0.948, 0.984, 1.000.

```bash
python run.py eval --labels labels/ --output metrics.json                                         # first set, with both splits
python run.py eval --labels labels/finance --resumes data/finance --output metrics_finance.json   # finance
```

**Repeating a run.** On the same setup, the scores repeat exactly: the final run gave the same development scores as the run before it. They do depend on llama.cpp's prompt reuse, which makes an
output depend slightly on the request before it: with `REUSE_PROMPT=off` the first set scored 44 instead of 46
(measured before the job description changed). **So a
difference of two or three answers proves nothing.**

**Docker on the laptop CPU, offline** (development questions, OCR instead of the vision model): 44 of 51 correct, F1 0.977, Recall@5 0.932, MRR 0.904,
citation accuracy 0.890, 9 of 9 correct refusals. The same five questions fail, and two more: q28 also names someone with a "similar" tool, and
q37 picks Emi Tanaka for the job instead of Nadia Rahman.

**Speed**, GPU: 17.6 s per resume and 2.9 s per question on the first set, 13.9 s and 2.4 s on finance. Docker on the laptop CPU:
51.7 s per resume and 39.2 s per question.

## 5. Improvement experiments (Task 2)

**Weakest part at the baseline: questions about all candidates.** Counting questions scored 1 of 5 and multi-candidate
questions 5 of 10, against 15 of 16 for questions about one person.

Each run adds one change to the row above it. Runs 0 to 2 share 44 questions. Sixteen questions about small details were then added, so
run 2 was repeated as 2b, the baseline for run 3. All runs cost USD 0. Each run belongs to an older commit, listed in
[experiments/README.md](experiments/README.md) with its full metrics file.

| Run | Correct | Counting | Multi | Recall@5 | MRR | Citation accuracy | s per question |
|---|---|---|---|---|---|---|---|
| 0 Baseline: 200-word pieces, vectors only | 25/37 | 1/5 | 5/10 | 0.796 | 0.752 | 0.500 | 4.5 |
| 1 + keyword search (BM25) | 29/37 | 2/5 | 8/10 | 0.907 | 0.899 | 0.439 | 5.0 |
| 2 + filters run by code | 33/37 | 5/5 | 9/10 | 0.907 | 0.899 | 0.659 | 3.8 |
| 2b Same as 2, more questions | 44/51 | 5/5 | 20/24 | 0.913 | 0.864 | 0.679 | 4.2 |
| 3 + pieces by section and job | 48/51 | 5/5 | 23/24 | 0.913 | 0.881 | 0.832 | 3.5 |

- **Keyword search helped** because a vector describes a whole piece and hides single words. The only text with a GPA was
  16th of 23 for the vectors, so the model never saw it. An exact word lifts it.
- **Filters helped** because a language model counts badly. Now it only names the field and the limit, and code counts. These questions
  also became faster: 1.4 s instead of 8.2 s on average.
- **Section pieces helped the vectors:** without keywords, Recall@5 rose from 0.754 to 0.883. With keywords it did not change,
  because keywords already covered most of what large pieces hid. Citations improved because the model reads
  less unrelated text (381 words instead of 579).

**The change I value most is cutting by section.** Each piece is about one thing, so its vector describes that thing and is easier to find.
Each of the three changes gained four answers, but this one improved the vector search itself, the core of a RAG system.

**How much to trust this:** 11 of the 44 questions were written because of the failures these changes target. On the 27 older answerable
questions the score is 23 in runs 0, 1 and 2. The gain is on the new kinds of question. The current version, after the changes below, scores 46 on the same 51
questions, two below run 3 and within the noise. All experiments used an earlier job description and two different job-fit questions.

**Later changes** (prompt reuse off, each against the version before it)

| Change | Before | After | Why |
|---|---|---|---|
| Read LaTeX PDFs that hold no space characters (reuse on) | Finance 16/26 | 24/26 | "FinancialAnalyst" was one word, so search missed it |
| Read narrow side columns separately | F1 0.956, 47/51 | F1 0.974, 45/51 | Skills no longer mix into jobs. Answers did not improve |
| Vision model reads scans, OCR checks numbers | F1 0.974, 45/51, 12.9 s per resume | F1 0.980, 46/51, 19.9 s | No real gain here: this set has clean English scans. On 5 Vietnamese scans OCR lost 31% of the words, the model 0.6% |
| OCR decides where the model's words stand | Finance as photos 22/26 | 25/26 | The model wrote dates below the wrong job (59 of 98 lines, now 5) |

## 6. Error analysis

All examples are from the runs in section 4, except number 10. Numbers 6 and 7 come from the held-out data.

| # | Input | What went wrong | Cause |
|---|---|---|---|
| 1 | q29 "Which candidates hold an AWS certification?" | Adds Ben Okafor, who only lists the skill "AWS Lambda" | **Model.** The right pages ranked first and second. It takes a skill for a certificate |
| 2 | q51 "Which candidates state a GPA?" | Refuses, although one resume says "GPA 3.5/4.0" | **Model.** The right page ranked first. "GPA above 3" works, because a filter answers it |
| 3 | q62 "Who gives talks to other programmers inside their own company?" | Refuses. Proof: "Speaker for the internal C++ guild" | **Search.** The right page is only 12th, and it shares no useful word with the question |
| 4 | q66 "Which candidate looks after the money of a student club?" | Refuses, although "Treasurer, Women in Computing" was sent | **Model, and probably extraction:** the role is missing from the JSON (see 8), so the profile does not show it |
| 5 | q69 "Who used to answer customer support tickets every day?" | Names the right person, then adds another "though the data does not confirm" it | **Model and rule.** Harmless for a reader, wrong under the strict rule |
| 6 | q27 "Which candidates currently lead or manage a team of people?" | Names 5 of 7. Farah Aziz and Marco Bianchi are missing | **Search and model.** Farah's best piece is only 22nd and 15 are sent. A piece of Marco's resume is 2nd, but the model skips him |
| 7 | Extraction, `resume_04`, `resume_17` | Projects "Harbor 2020" and "Ledgerlite 2015"; the only year of a degree is saved as its start, not its end | **Extraction.** The year stands beside the name. These are all the project errors in the first set |
| 8 | Extraction, `resume_02`, `resume_04`, `resume_07`, `fin_02` | Roles in clubs and volunteer work are missing from `experience` | **Extraction.** They stand under other headings ("Activities", "Leadership"). These are 5 of the 7 missed jobs; row 9 holds the other 2 |
| 9 | Extraction, `fin_08`, `fin_03`, `fin_04`, `fin_06` | "Harmattan Energy Lagos, Nigeria" as company; "Hanoi" as field of study | **Layout, probably.** The city shares a line with the company or degree, and the text keeps no sign of the gap between them |
| 10 | A page shrunk to 66 dpi, and a Vietnamese scan | A year 2025 read as 2023; the name Bạch Đằng read as Bách Đẳng | **Vision model.** It writes text that looks right. OCR caught 22 of 24 wrong numbers in one test, but wrong words are never caught |

Smaller patterns: spoken languages end up in `skills` (3 resumes), and `degree` repeats the field of study ("BSc in Computer Science"), one reason why only 66%
of the other education values are right in the first set (43% in the held-out part) although F1 for education is 1.0.

**The most serious failure is missing a good person** (rows 2, 3, 4 and 6). A wrongly added person comes with a quote that a recruiter can check.
A missed person leaves no trace: the answer looks normal, and a good candidate loses the chance.

**What the scores hide.** Some answers counted as right contain errors, which only reading them showed. For q37 "Who is the most suitable candidate for
the job?" the answer rightly picks Nadia Rahman, but says that Emi Tanaka has "less than 4 years" of experience (her resume lists jobs since 2018), and does not say
that nobody in the set mentions LLM work, which the job asks for. For q26 it names two people but proves only one. The rules check names and key facts,
not every statement. They are also too strict at times: held-out answers q24 (adds that Tom Becker does not have the certificate) and q32 (names the right
person second) are right for a reader, but they stay counted as wrong.

## 7. Limitations

- **Labels:** drafted and rechecked by AI. I checked only a small sample (3 of 23 resumes, 10 of 105 questions). The same author made the resumes, questions and system, so real resumes will probably score lower.
- **Held-out data** is small and has the same author and style as the rest. A few questions typed by hand while testing touched the same resumes, but no
  held-out question was scored before the final run.
- **Docker** uses OCR alone and is slow on a CPU. The "best candidate" answer changed between GPU and CPU, so a person must check it. A GPU in Docker was not tested.
- **English only.** Without the vision model, Vietnamese accents are often lost ("Phm Qunh Như").
- **Filters** cover nine fields. Questions without a number ("who knows X and Y") or with "not" go to search, which can miss or add people.
- **Size:** with many more resumes, not all profiles fit in the prompt, so questions about everyone depend more on search.
- **Next:** give club roles their own rule in extraction, require a quote for every person named, and add a job-fit path that checks each
  requirement in code.
