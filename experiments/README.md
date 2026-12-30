# Experiments

One change at a time, each on top of the one before. All runs: `eval --split dev` on an RTX 4050 laptop
GPU without Docker, Qwen3.5 4B, 2026-12-30. The held-out questions have not been scored. **The labels
are still drafts that no person has checked**, so these numbers are provisional.

**Weakest part at the baseline:** questions about all candidates. Counting questions scored 0.2 and
multi-candidate ones 0.5, against 0.94 for questions about one named candidate.

| Run | Correct answers | Count | Multi | Recall@5 | MRR | Citation accuracy per question | Refusals right | Wrong refusals | Mean time |
|---|---|---|---|---|---|---|---|---|---|
| [0 Baseline](0_baseline.json) | 25/37 (0.676) | 1/5 | 5/10 | 0.796 | 0.752 | 0.828 | 7/7 | 5 | 4.5 s |
| [1 Keyword search](1_keyword_search.json) | 29/37 (0.784) | 2/5 | 8/10 | 0.907 | 0.899 | 0.827 | 7/7 | 1 | 5.0 s |
| [2 Filters](2_filters.json) | 33/37 (0.892) | 5/5 | 9/10 | 0.907 | 0.899 | 0.923 | 7/7 | 0 | 3.8 s |

Every run is free: all models are local.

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
- Three two-column resumes have mixed columns, so their pieces mix sections too. The fix is reading order
  in `src/load.py`, not chunking.

**Still wrong:** "gives talks inside their own company" (the proof is not among the 15 pieces), the first job,
and the best match for the job. Seen in the chat: "who has won an award?" misses Clara Voss, whose resume says
"prize" (that piece ranked 3rd, so the model skipped it, not the search), and "who knows both Docker and Kubernetes?" adds one person.
