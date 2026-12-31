# Dataset

20 fictional resumes in `resumes/`. No real person appears here: names, employers and schools are
invented and emails use `example.com`. File names are neutral so they do not reveal a name.

| Files | Type | Layouts |
|---|---|---|
| `resume_01`–`08` | 8 text PDFs, one with 3 pages | single column (3), two columns, narrow sidebar, right sidebar, timeline, colored header |
| `resume_09`–`14` | 6 image-only PDFs, one with 2 pages | single column (3), two columns, narrow sidebar, colored header |
| `resume_15`–`20` | 6 images | single column (3), two columns, dark sidebar, right sidebar at low resolution |

**Origin:** the texts were written with AI help (Claude) in [scripts/resumes.txt](../scripts/resumes.txt),
and [scripts/make_resumes.py](../scripts/make_resumes.py) prints them with a browser. The scans and
photos are **simulated** (tilt, blur, noise, shadow, perspective, JPEG). None was printed and scanned yet.

**On purpose:** two people named Daniel Reyes, a missing phone and a missing email, a student without a
job, a referee's email, a name with Vietnamese accents, an email broken over two lines, and many date styles.

**Finance set:** `finance/` holds 8 more fictional resumes for finance jobs, with their own labels in
`labels/finance/` (8 resumes, 30 questions, all `dev`, all unchecked). Six use the common one-column LaTeX format
(employer and city on one line, title and dates on the next), one of them with 2 pages; one is a simulated scan of
that format and one has a right sidebar. The seven text PDFs contain no space characters, as LaTeX files often
do. The texts are in [scripts/finance.txt](../scripts/finance.txt). Making them needs the Windows Georgia font.

**Vietnamese scans:** `vietnamese/` holds 5 fictional scans, photos and images, two of them fully in Vietnamese and three in
English with Vietnamese names. They are used only to compare OCR with a vision model, so they have no labels: the true text is
[scripts/vietnamese.txt](../scripts/vietnamese.txt).

## Labels

- `labels/ie_gold.json`: fields of 15 resumes. 11 are `dev`; 4 are `test`, to be scored only at the end.
- `labels/qa_gold.jsonl`: 75 questions: 20 single-candidate, 31 multi-candidate, 8 counting, 5 comparison, 2 job-fit
  and 9 that cannot be answered. Questions q45 to q75 were drafted after seeing the system fail on similar ones.

**Status: drafted by Claude from the rendered pages, a random sample checked by a person.** Each label has
`"checked": false` until a person compares it with the resume. On 2026-12-31 Claude compared all 23 labeled resumes and 105
questions, finance set included, with the text the resumes were printed from. One question changed: q75 asked who has written
"a book", which Sofia Costa's photo guide could be, and now asks about "a novel". Later the same day the
job description changed to an AI engineer, so Claude wrote new labels for q37 and q38 from the resumes, before the system answered them. This is a second look by the same AI that
drafted the labels, not an independent check. After that, the author of this project checked 3 random resumes (01, 11, 20) and 10 random
questions (q04, q11, q17, q32, q38, q48, q55, q63, q73, q75) and found no mistake. The rest is unchecked. `python scripts/label_sheet.py` writes
`.store/label_check.html`, which shows each resume next to its labels. The system's own output was
not used. `tests/test_labels.py` checks that every label value is in the resume's text.

### Labeling rules

- Copy text as written, including date style and capitals. Leave out the city after an employer.
- A single date goes in `end`. "BSc in Physics" is degree `BSc`, field `Physics`.
- Volunteer and society roles count as experience. Spoken languages, awards and talks are not labeled.
- `skills` holds only the skills section. A project's `technologies` holds only those named with it.
- `key_facts` lists what a right answer must contain, with accepted wordings for each fact.
- `choices` lists the right pick first, then the wrong ones. Comparisons need it, because an answer
  can hold both facts and still pick the wrong person. So does q18, "first job".
- The two job-fit answers depend on `job_description.md` and must be checked again when it changes.

## Limits

One author wrote the resumes, the draft labels and the system, so scores may be better than on
unknown resumes. Most resumes fill half a page, which is shorter than many real ones.
