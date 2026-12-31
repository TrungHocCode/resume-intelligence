# How AI was used

**Tool:** Claude Code with Claude Opus, and no other AI tool. The product itself uses only local models (see the [README](README.md)).

| What I did | What Claude did |
|---|---|
| Chose the approach and the local models | Explained the options and wrote the design |
| Suggested fixes and tests: cutting by section, finance resumes, a vision model, PDFs as photos | Wrote the code and tests, and measured each change |
| Tried the chatbot as a user and reported wrong or slow answers | Found the causes and fixed them |
| Decided what the job description asks for, and which failure matters most | Wrote the fictional resumes, the draft labels and the text of the documents from my notes |

## How we worked

1. **Design first.** A written design and a build plan were approved before any code.
2. **One step at a time.** Claude stopped after each step, and I decided whether to go on.
3. **Measure each change.** Each idea was scored against the version before it. Results that did not improve are in
   [experiments/README.md](experiments/README.md) too.

## Key prompts

These are my own words, shortened and with small language corrections.

| Prompt | What came out of it |
|---|---|
| "I think I will focus on local models, this is my main field, first we need to discuss the skeleton of project" | Every model is local |
| "Which RAG technique do you think is OK with this, how about graph RAG" | Graph RAG was compared and rejected |
| "What if we ask some questions like how many people have GPA > 3.6? Can our product give the right answer" | It could not. This led to filters run by code: counting questions went from 2 to 5 right of 5 |
| "I think we should chunk by section, chunk by 200 words now is not good" | Section pieces: 44 to 48 right of 51 |
| "Next we should test on resumes of the financial field" | The finance set, which showed that LaTeX PDFs lost their spaces: 16 right of 26 before the fix, 24 after |
| "Instead of using OCR, how about using VLM" | The comparison, then the reader that combines both |
| "You can try to turn PDF file into image and test" | The mistake below |

## Where the AI was wrong, and how it was noticed

**Claude said the vision model read scans almost perfectly.** It had counted missing words, and on clean English scans the count was zero.
So it made that model the reader for scans.

I then asked to turn the PDFs into images and test those. The words were still there, but correct answers on the finance resumes fell
from 26 to 22 of 26. The model had written the dates at the right edge below the bullets, next to the *following* job. This broke
59 of 98 lines with a date. A count of missing words cannot see that.

Two new instructions for the model did not help. The fix was to take the words from the model and their place on the page from OCR:
5 broken lines and 25 of 26 right.

**What it taught:** a good score on a part does not show that the whole works. The same files in another format, scored from start to
end, showed it at once.

**Two smaller ones**

- When a score fell from 48 to 46, Claude first called it random. Repeating both versions gave exactly the same scores, so it was not. The
  cause was prompt reuse in llama.cpp, where one request slightly changes the next.
- One test for a bug also passed without the fix, so it proved nothing. It was rewritten.

## What AI did not replace

The labels were drafted by Claude and compared with the resumes by Claude again. That is not an independent check, so I
checked a random sample myself: 3 resumes and 10 questions, all correct. The evaluation still warns that the other labels are unchecked.

## What I learned

I learned how a RAG system is built from start to end: reading, cutting into pieces, search, and answers with proof. This is still a
basic architecture, but it works well on our test data, and I can see where to improve it to serve recruiters better.
