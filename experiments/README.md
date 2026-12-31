# Experiments

One change at a time, each on top of the one before. All runs except 11 and 12: `eval --split dev` on an RTX 4050 laptop
GPU without Docker, Qwen3.5 4B, 2026-12-30. The held-out questions were scored only in run 12. **Most labels
are drafts that no person has checked** (3 resumes and 10 questions were, after the last run), so these numbers are provisional.

**Weakest part at the baseline:** questions about all candidates. Counting questions scored 0.2 and
multi-candidate ones 0.5, against 0.94 for questions about one named candidate.

| Run | Correct answers | Count | Multi | Recall@5 | MRR | Citation accuracy per question | Refusals right | Wrong refusals | Mean time |
|---|---|---|---|---|---|---|---|---|---|
| [0 Baseline](0_baseline.json) | 25/37 (0.676) | 1/5 | 5/10 | 0.796 | 0.752 | 0.828 | 7/7 | 5 | 4.5 s |
| [1 Keyword search](1_keyword_search.json) | 29/37 (0.784) | 2/5 | 8/10 | 0.907 | 0.899 | 0.827 | 7/7 | 1 | 5.0 s |
| [2 Filters](2_filters.json) | 33/37 (0.892) | 5/5 | 9/10 | 0.907 | 0.899 | 0.923 | 7/7 | 0 | 3.8 s |

Every run is free: all models are local.

**Which code made which run.** Check out the commit, then run `eval --split dev` (add `--labels labels/finance --resumes data/finance`
for finance). "Reuse off" runs before `REUSE_PROMPT` existed used a small script that sent the same setting.

| Runs | Commit with the code |
|---|---|
| 0 | `b8bf5c4`, with the questions of `4dfca96` |
| 1 | `4dfca96` |
| 2 | `ec7788b` |
| 3 | `ec7788b`, with the questions of `a6219ab` |
| 4 | `a6219ab` (4b changes the number of pieces to 5) |
| 5 to 5g | "Before": `6e34ac6` with the finance files of `6b3ef83`. "After": `6b3ef83`. 5b is a step between them that was not committed alone |
| 6 | `187a0ca` |
| 8 | `d9db7eb` |
| 9 | "After" and "original": `3b629ef`. "Before" is a step before it that was not committed alone |
| 10 | The commit that adds the file |

**1. Keyword search.** BM25 ranking merged with the vector ranking by reciprocal rank fusion. The
vectors ranked the only text with a GPA 16th of 23, so the model never saw it. An exact word now lifts it.

**2. Filters.** For a question with a number or "how many", the model only names a filter (field,
comparison, value). Code applies it to every resume, counts, and quotes the proof. A language model
asked to count miscounted. These questions now take 1.4 s on average instead of 8.2 s. The first version let the model
write `>` and `>=`; it read "after 2018" as "2018 or later" and "a master degree" as "any degree". Words
such as `more_than` and typed values fixed that. A question the filter cannot express goes to search.

**How far to trust runs 0 to 2**

- The 11 new development questions (10 answerable) were written because of the failures these changes
  target, and the second change was adjusted after reading its answers. On the 27 older answerable
  questions the score is 23 in all three runs: nothing got worse, and nothing got better.
- Not measured on CPU. A filter question replaces the model's cached profiles, so the next ordinary
  question may be slower there.

**Still wrong:** both job-fit questions (the most senior person is picked, not the best match), a first job
(the model orders dates wrongly), and one list that names an extra person. Seen in the chat: "who does
not know X", "who knows X and Y" without a number, and the years of experience of one named person.

## Section pieces

**Problem:** pieces of 200 words cut 20 resumes into only 23 pieces, so one vector stood for almost a
whole resume. **Change:** one piece per section and per dated job, 134 in total, with the name and section
in front of the embedded text. The 15 best pieces are sent, at most about 1,000 words.

16 questions about small details were added first, so run 3 repeats run 2 on the larger set (51
answerable, 9 not). *Proof sent* is the share of labeled proofs inside the text the model receives, for the
14 new questions that have one. The page metrics alone would flatter small pieces.

| Run | Correct answers | Recall@5, vectors only | MRR, vectors only | Recall@5 with keywords | Proof sent | Words sent | Citation accuracy | Mean time |
|---|---|---|---|---|---|---|---|---|
| [3 Words, top 5](3_words_200.json) | 44/51 | 0.754 | 0.681 | 0.913 | 13/14 | 579 | 0.679 | 4.2 s |
| [4 Sections, top 15](4_sections.json) | 48/51 | 0.883 | 0.835 | 0.913 | 13/14 | 381 | 0.832 | 3.5 s |
| [4b Sections, top 5](4b_sections_top5.json) | 46/51 | 0.883 | 0.835 | 0.913 | 13/14 | 132 | 0.820 | not comparable |

All 9 refusals are right in every run.

- **The vectors got much better**, which was the point. With keywords added, Recall@5 did not change:
  keywords had already covered most of what the large pieces hid.
- **Answers improved because the model reads less unrelated text**: fewer extra people are named, and more
  quotes point to the right page.
- **One of the 48 is generous.** For "most suitable candidate" the answer lists six people and starts with a
  right one, which the rule accepts. Judged by hand it is 47.
- Top 15 was chosen on these same questions, and the gap to top 5 is two answers, so it is weak evidence.
- In run 4b another program was using the machine, so its times mean nothing.
- Three two-column resumes had mixed columns, so their pieces mixed sections too. Fixed later, see "Narrow sidebars".

**Still wrong:** "gives talks inside their own company" (the proof is not among the 15 pieces), the first job,
and the best match for the job. Seen in the chat: "who has won an award?" misses Clara Voss, whose resume says
"prize" (that piece ranked 3rd, so the model skipped it, not the search), and "who knows both Docker and Kubernetes?" adds one person.

## Finance resumes in a LaTeX format

**Test:** 8 new fictional finance resumes and 30 questions (26 answerable), written before any fix. Seven are set
like LaTeX sets them: gaps between the words, but no space characters in the file.

**Problem 1:** the reader needed a gap of 0.3 of the letter height to see a new word, and LaTeX leaves about 0.28.
"Financial Analyst" became "FinancialAnalyst". The same code split joined letters ("Soft ware").
**Problem 2:** in this format the employer stands one line above the dates. Each job piece began at the dates, so the
employer's name ended up in the piece of the job before it.

| Run | Correct answers | Extraction F1 | Recall@5 | Citation accuracy | Wrong refusals |
|---|---|---|---|---|---|
| [5 Before](5_finance_before.json) | 16/26 | 0.933 | 0.942 | 0.967 | 4 |
| [5b Words split](5b_finance_spaces_fixed.json) | 24/26 | 0.974 | 0.981 | 1.0 | 2 |
| [5c Employer kept with its job](5c_finance_employers.json) | 25/26 | 0.974 | 0.981 | 1.0 | 1 |

All 4 refusals are right in every run. The second fix gained one answer, which is within the noise described
below. It stays because the pieces were plainly wrong. The set was used to find both problems, so it is a
development set, not proof for unseen resumes. Extraction F1 hardly shows problem 1, because the scorer ignores spaces.

**The first set, and how much the numbers move by themselves**

After both fixes the first set fell from 48 to 46 of 51 ([5d](5d_first_set_after.json)). Repeating each version gave
exactly the same scores, so it was not random. But a scan whose text had not changed was extracted differently.
The cause is llama.cpp's prompt reuse: it keeps the start of the previous prompt, and tiny rounding differences in
it change later output. `resume_14` gave 10 or 15 skills depending only on which resume was read before it.
With `"cache_prompt": false` in every request the order has no effect:

| First set, reuse off | Correct answers | Extraction F1 | Recall@5 | Citation accuracy | Refusals right | Mean time |
|---|---|---|---|---|---|---|
| [5e Before both fixes](5e_first_set_before_no_reuse.json) | 45/51 | 0.956 | 0.913 | 0.824 | 9/9 | 3.9 s |
| [5f After both fixes](5f_first_set_after_no_reuse.json) | 47/51 | 0.956 | 0.913 | 0.745 | 8/9 | 4.1 s |

[Finance with reuse off](5g_finance_no_reuse.json) scores 26/26.

- **The same version scores 48 or 45 depending on this setting. A gap of two or three answers proves nothing**,
  and that includes top 15 against top 5 above.
- The refusal counted as wrong says "not provided in the resume data", which is true but not marked as a refusal.
- Reuse stays on in the product. It saves about 0.5 s per question on the GPU, and probably more on a CPU (not measured).

## Narrow sidebars

**Problem:** a column had to fill 20% of the page. The sidebars of `resume_03`, `08` and `14` fill 12% to 17%, so
their lines were mixed into the jobs. Lowering the limit would tear right-aligned dates from their jobs.
**Change:** a narrower column also counts when it holds a heading such as "Skills", at least three lines
without digits, and most of its lines do not stand on a row of the main text.

| First set, reuse off | Extraction F1 | MRR | Correct answers | Refusals right |
|---|---|---|---|---|
| [5f Before](5f_first_set_after_no_reuse.json) | 0.956 | 0.881 | 47/51 | 8/9 |
| [6 After](6_columns_no_reuse.json) | 0.974 | 0.896 | 45/51 | 9/9 |

- All three resumes now read in the right order, and no other resume's text changed. The finance set stays at 26/26.
- **Correct answers did not improve.** "Ivan Petrov's first job" (`resume_08`) is right for the first time, but q29, q66 and
  q69 became wrong: a missing person, a wrong refusal, and an extra person. Two or three answers are within the noise above.
- Checked on 24 sidebar pages made for this test (6 texts, widths 24 to 38 mm, left and right, 4 fonts), which
  were not used to choose the rule: all 24 read in the right order. A sidebar without a known heading still gets mixed.

## OCR or a vision language model for images

**Question:** should scans go to Qwen3.5 4B, which can read images with a 672 MB extra file, instead of RapidOCR?
Both got the same 28 images ([all output](7_ocr_or_vlm.json), `scripts/compare_readers.py`). *Missing* counts true words
that are not in the output, ignoring upper case but not accents. The product was not changed for this test.

| Images | True words | OCR missing | VLM missing | OCR s/page | VLM s/page, GPU |
|---|---|---|---|---|---|
| 13 scans and photos, English | 1408 | 13 (0.9%) | **0** | 2.9 | 9.1 |
| 5 scans with Vietnamese | 521 | 160 (31%) | **3 (0.6%)** | 2.6 | 8.3 |
| 10 pictures (certificates, badges, 2 without text) | 125 | 11 (8.8%) | **2 (1.6%)** | 0.8 | 1.2 |

**On a CPU** the VLM took 228 s and 143 s for one page (2 pages timed) and 20 s for a certificate.

**The VLM rewrites.** All 5 of its wrong words look like real text: it corrected two typos on purpose left in a certificate,
turned "Cần Thơ and Vĩnh Long" into "Cần Thơ và Vĩnh Long", and changed the name Bạch Đằng to Bách Đẳng.

**Poor images.** Six pages were shrunk and saved as low-quality JPEG (one run, throwaway script):

| Size | True words | OCR missing | VLM missing | True numbers | OCR numbers lost or wrong | VLM numbers lost or wrong |
|---|---|---|---|---|---|---|
| 90 dpi | 659 | 60 | 14 | 98 | 3 | 8 |
| 66 dpi | 659 | 231 | 26 | 98 | 28 | 13 |

The VLM is better on words but fails more quietly. It left out a whole column of dates twice, once at 90 dpi, and at
66 dpi it wrote 2023 for 2025 and 2019 for 2020. OCR errors such as "z0z1" are easy to spot; these are not.

**Limits:** the scans are simulated and the author made them, the Vietnamese group has 5 pages, and
RapidOCR was used with its default model, which is not made for Vietnamese. A Vietnamese OCR model was not tried.
Effects on extraction and answers were not measured.

## The two readers combined

**Change:** with a GPU, the vision model reads scans and pictures inside PDFs, and OCR checks its numbers. Without one, OCR
reads alone, as before. Pictures inside PDFs were ignored until now, in both cases.

**Do the warnings work?** Clean images from the test above, and 17 of them shrunk to about 90 and 66 dpi (one run):

| Images | With a wrong or lost number | Of these, warned | Warned although all numbers were right |
|---|---|---|---|
| 27 clean | 0 | - | 1 |
| 17 at 90 dpi | 2 | 2 | 5 |
| 17 at 66 dpi | 9 | 9 | 6 |

22 of the 24 wrong numbers were named in the warning. Single digits are not checked, and wrong words are not noticed at all.
The rule was written after seeing 6 of these pages fail, so this is not a test on unseen data.

| First set, reuse off | F1, scans | F1, all | Correct answers | Citation accuracy | Wrong refusals | Seconds per resume |
|---|---|---|---|---|---|---|
| [6 OCR only](6_columns_no_reuse.json) | 0.957 | 0.974 | 45/51 | 0.731 | 1 | 12.9 |
| [8 Combined](8_combined_no_reuse.json) | 0.979 | 0.980 | 46/51 | 0.819 | 2 | 19.9 |

The answers did not really change: the gap is one, and the first set has no Vietnamese scans or poor images, where the change
matters most. The first version checked only the quotes. In a trial chat it gave a wrong year without a warning, because the
quote left the date out; the answer text is now checked too.

## The same resumes as photos

**Test:** `scripts/pdf_to_images.py` turns the 15 PDFs with text into images, so the same labels score both. "Photos" below are
tilted, unevenly lit and shrunk to 1280 pixels, as a chat app does. They are simulated, not taken with a phone. Reuse off.

**What it showed:** the vision model read nearly every word, but finance answers fell from 26 to 22. It wrote the dates and
places at the right edge below the bullets of their job, next to the following job. 59 of 98 lines with a date were broken this
way, and jobs were no longer cut into separate pieces. Two other instructions for the model did not help (59 still broken with
one; the other was stopped before its last file and looked no better). A count of missing words cannot see this.

**Change:** the model gives the words and OCR gives the place of each line on the page (`on_rows` in `src/load.py`). 5 of 98
lines stay broken. Fixed on the way: a last page with one short line was lost without a warning, a column of only dates was put
at the end (`resume_11`, `resume_18`), and short text pages were read by OCR although their own text was fine.

| Correct answers | Original files | Photos, before | Photos, after | Photos, OCR only, after |
|---|---|---|---|---|
| Finance | [26/26](9_finance_original.json) | [22/26](9_finance_photos_before.json) | [25/26](9_finance_photos_after.json) | [21/26](9_finance_photos_ocr_only.json) |
| First set | [44/51](9_first_set_original.json) | [46/51](9_first_set_photos_before.json) | [48/51](9_first_set_photos_after.json) | [45/51](9_first_set_photos_ocr_only.json) |

"Before" already includes the fix for the lost page. Not better: on the original files of the first set the answers went from
46 to 44 (q28, q37 and q69 wrong, q38 right), and field F1 on the photographed text resumes went from 0.982 to 0.958 (first set) and from
0.983 to 0.971 (finance), about the values of the original PDFs. Differences of two or three answers are within what small
changes in the prompt cause, so only the finance recovery has a cause that we traced.

## The current version

These are the numbers in the report: the normal command with default settings, on 2026-12-31, after the job description became an AI
engineer. Every earlier run used a backend engineer job.

| Set | Correct answers | Extraction F1 | Recall@5 | MRR | Citation accuracy | Refusals right | s per resume | s per question |
|---|---|---|---|---|---|---|---|---|
| [10 First set](10_current_first_set.json) | 46/51 | 0.980 | 0.932 | 0.914 | 0.860 | 9/9 | 17.2 | 3.0 |
| [10 Finance](10_current_finance.json) | 26/26 | 0.974 | 0.981 | 0.897 | 1.000 | 4/4 | 13.9 | 2.4 |

- With the old job description and its two questions, the same code scored 46/51 too, with Recall@5 0.913, MRR 0.896 and citation accuracy 0.781.
  **The higher values come from the two new questions, not from a better system.** The same five questions stay wrong.
- With the old questions, `REUSE_PROMPT=off` gave 44/51 and the same other scores as run 9, so that run repeats.
- The labels of both new questions were written from the resumes before the system answered them.

**The same version in Docker on the laptop CPU**, built from a fresh clone of `52321c1`, without internet, OCR instead of the vision model:

| Set | Correct answers | Extraction F1 | Recall@5 | MRR | Citation accuracy | Refusals right | s per resume | s per question |
|---|---|---|---|---|---|---|---|---|
| [11 First set, CPU](11_docker_cpu_first_set.json) | 44/51 | 0.977 | 0.932 | 0.904 | 0.890 | 9/9 | 51.7 | 39.2 |

- The same five questions are wrong, and also q28 (adds someone who uses Power BI, "a similar tool") and q37 (picks Emi Tanaka, not Nadia Rahman).
- Two answers are within the noise, so this does not show that OCR alone makes the answers worse.

**The final run**, once, on the GPU, with `eval --labels labels/ --output metrics.json`: [12 Final, first set](12_final_first_set.json). The code,
labels and data are those of run 10, and nothing was changed after it.

| Part | Correct answers | Extraction F1 | Recall@5 | MRR | Citation accuracy | Refusals right |
|---|---|---|---|---|---|---|
| Held out | 12/15 | 0.954 | 0.861 | 0.778 | 0.932 | none asked |
| Development | 46/51 | 0.980 | 0.932 | 0.914 | 0.860 | 9/9 |
| All | 58/66 | 0.973 | 0.916 | 0.883 | 0.885 | 9/9 |

- The development scores are the same as in run 10. Speed: 17.6 s per resume, 2.9 s per question, 10 min 36 s in total.
- Wrong held-out answers: q24 and q32 (right for a reader, wrong under the rules) and q27 (misses two of seven people).
