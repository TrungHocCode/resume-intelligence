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

**How far to trust this**

- The 11 new development questions (10 answerable) were written because of the failures these changes
  target, and the second change was adjusted after reading its answers. On the 27 older answerable
  questions the score is 23 in all three runs: nothing got worse, and nothing got better.
- Not measured on CPU. A filter question replaces the model's cached profiles, so the next ordinary
  question may be slower there.

**Still wrong:** both job-fit questions (the most senior person is picked, not the best match), a first job
(the model orders dates wrongly), and one list that names an extra person. Seen in the chat: "who does
not know X", "who knows X and Y" without a number, and the years of experience of one named person.
