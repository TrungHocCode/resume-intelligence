"""Split resumes into chunks, embed them, and search them."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import jsonschema
import numpy as np

from src.extract import SCHEMA, empty_record, extract_resume
from src.llm import LLM, LLMError
from src.load import LoadError, Page, cached_pages, file_sha256, list_resumes, load_document

EMBED_CHARS = 4000  # keeps one chunk inside the embedding model's 2048-token window
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
KEYWORD = re.compile(r"[^\W_][\w+#]*(?:[.'-]\w+)*")  # keeps C++, C#, Node.js and scikit-learn whole
STOP_WORDS = set(
    "a about an and any are as at be been by can candidate candidates did do does for from had has have how "
    "i in is it know knows list many me more most much of on or people person resume resumes show than that "
    "the their them there they to use used uses was were what when where which who whose will with work "
    "worked works you".split()
)
FUSION = 60  # the usual constant of reciprocal rank fusion


class NoIndexError(Exception):
    pass


# A heading is a line made only of these words, with at least one from the first group.
_TOPICS = (
    "experience|employment|history|background|education|qualifications?|skills?|projects?|certifications?|certificates?|"
    "licen[cs]es?|languages?|summary|profile|objective|about|contact|awards?|honou?rs?|achievements?|publications?|talks?|"
    "interests?|hobbies|activities|volunteering|community|references?|courses?|training|strengths|expertise|leadership|competenc(?:ies|e)"
)
_EXTRAS = (
    "work|professional|career|academic|technical|key|core|selected|personal|relevant|other|additional|volunteer|"
    "research|tools|and|&|me|of|my"
)
HEADING = re.compile(rf"(?=.*(?:{_TOPICS}))(?:{_TOPICS}|{_EXTRAS})+:?")
JOBS = re.compile("experience|employment|history|professional background")
MONTH = re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*", re.IGNORECASE)
# "2015 - 2017" or "Mar 2020 – Present", on a line that also says what happened then.
DATES = re.compile(
    r"(?:19|20)\d\d\S*\s*(?:-|–|—|to)\s*(?:\S+\s+)?(?:\S*(?:19|20)\d\d|present|now|today|current)", re.IGNORECASE
)


@dataclass(frozen=True)
class Chunk:
    resume_id: str
    page: int
    text: str
    section: str = ""


def _heading(line: str) -> str:
    """The section name if the line is a heading. PDF text can say "Educati on", so spaces are ignored."""
    squeezed = "".join(strip_accents(line).lower().split())
    if len(squeezed) > 50 or not HEADING.fullmatch(squeezed):
        return ""
    return " ".join(re.findall(f"{_TOPICS}|{_EXTRAS}", squeezed))


def _starts_job(line: str) -> bool:
    dates = DATES.search(line)
    return bool(dates and re.search(r"[^\W\d_]{3}", MONTH.sub("", line[:dates.start()] + line[dates.end():])))


def _can_be_employer(line: str) -> bool:
    return line.lstrip()[:1].isalnum() and not line.rstrip().endswith(".") and not _heading(line) and not _starts_job(line)


def chunk_pages(resume_id: str, pages: list[Page], size: int = 200, overlap: int = 40) -> list[Chunk]:
    """One piece per section and per dated job, never across pages. Pieces over `size` words, such as
    resumes without known headings, are cut into overlapping windows."""
    chunks = []
    section = ""
    lines_in, employer_above = 0, None  # lines since the heading; does one line stand above the first dates?
    for page in pages:
        pieces, start, above = [], 0, None  # (section, start, end) in the page text
        for line in re.finditer(r"[^\n]+", page.text):
            heading = _heading(line.group())
            if heading or (JOBS.search(section) and _starts_job(line.group())):
                cut = line.start()
                if not heading:
                    if employer_above is None:
                        employer_above = lines_in == 1
                    if employer_above and above and _can_be_employer(above.group()):
                        cut = above.start()
                pieces.append((section, start, cut))
                start = cut
            if heading:
                section, lines_in, employer_above = heading, 0, None
            else:
                lines_in += 1
            above = line
        pieces.append((section, start, len(page.text)))
        # A heading without text joins the next piece: its first job, or in mixed columns the next heading.
        for i in range(len(pieces) - 1, 0, -1):
            (name, begin, end), (after, _, last) = pieces[i - 1:i + 1]
            if _heading(page.text[begin:end]):
                pieces[i - 1:i + 1] = [(name if name == after else f"{name}, {after}", begin, last)]
        for name, begin, end in pieces:
            words = list(re.finditer(r"\S+", page.text[begin:end]))
            for first in range(0, max(len(words) - overlap, 1), size - overlap):
                window = words[first:first + size]
                if window:
                    text = page.text[begin + window[0].start():begin + window[-1].end()]
                    chunks.append(Chunk(resume_id, page.number, text, name))
    return chunks


def strip_accents(text: str) -> str:
    """Drop accents and curly apostrophes, keep letter case."""
    decomposed = unicodedata.normalize("NFKD", text.replace("\u2019", "'"))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _keywords(text: str) -> list[str]:
    return [word for word in KEYWORD.findall(strip_accents(text).lower()) if word not in STOP_WORDS]


def keyword_scores(question: str, texts: list[str]) -> list[float]:
    """BM25 score of each text; 0 means it shares no word with the question.

    shortcut: counts every text again for each question, store the counts from about 10,000 chunks.
    """
    counts = [Counter(_keywords(text)) for text in texts]
    average = sum(map(Counter.total, counts)) / len(counts) or 1
    scores = [0.0] * len(texts)
    for word in set(_keywords(question)):
        holders = sum(word in count for count in counts)
        weight = math.log(1 + (len(counts) - holders + 0.5) / (holders + 0.5))
        for i, count in enumerate(counts):
            length = 0.25 + 0.75 * count.total() / average
            scores[i] += weight * count[word] * 2.5 / (count[word] + 1.5 * length)
    return scores


@dataclass
class Index:
    records: dict[str, dict]
    pages: dict[str, list[Page]]
    chunks: list[Chunk]
    vectors: np.ndarray

    def named_in(self, question: str) -> list[str]:
        """Resume IDs of the candidates whose name appears in the question.

        A full name counts in any letter case. One part of a name counts only when it is clearly
        used as a name, so that "Who will..." does not match a candidate called Will.
        """
        plain = strip_accents(question)
        words, name_like = [], []
        for match in WORD.finditer(plain):
            word = match.group()
            possessive = word.lower().endswith("'s")
            starts_sentence = plain[:match.start()].rstrip()[-1:] in ("", ".", "?", "!", ":")
            words.append((word[:-2] if possessive else word).lower())
            name_like.append(possessive or (word[0].isupper() and not starts_sentence))

        matched: dict[str, set[int]] = {}
        for resume_id, record in self.records.items():
            name = [word.lower() for word in WORD.findall(strip_accents(record["name"] or ""))]
            found = {
                i for i, word in enumerate(words)
                if name_like[i] and len(word) > 1 and word in name
            }
            if len(name) > 1:
                for i in range(len(words) - len(name) + 1):
                    if words[i:i + len(name)] == name:
                        found.update(range(i, i + len(name)))
            if found:
                matched[resume_id] = found
        # "Maya Lindqvist" should not also bring in Maya Chen.
        return [
            resume_id for resume_id, found in matched.items()
            if not any(found < other for other in matched.values())
        ]

    def rank_by_meaning(self, question: str, llm: LLM) -> list[Chunk]:
        """Every chunk, closest vector first."""
        scores = self.vectors @ llm.embed([question], query=True)[0]
        return [self.chunks[i] for i in np.argsort(-scores, kind="stable")]

    def rank(self, question: str, llm: LLM) -> list[Chunk]:
        """Every chunk, best first, by meaning and by shared words (reciprocal rank fusion)."""
        by_meaning = self.rank_by_meaning(question, llm)
        words = dict(zip(self.chunks, keyword_scores(question, [f"{c.section} {c.text}" for c in self.chunks])))
        by_words = sorted((chunk for chunk in self.chunks if words[chunk] > 0), key=lambda c: -words[c])
        score: Counter[Chunk] = Counter()
        for order in (by_meaning, by_words):
            for place, chunk in enumerate(order, 1):
                score[chunk] += 1 / (FUSION + place)
        return sorted(by_meaning, key=lambda chunk: -score[chunk])

    def pick(self, question: str, ranked: list[Chunk], k: int) -> list[Chunk]:
        """The top k chunks, or a fair share from each candidate the question names."""
        named = self.named_in(question)
        if not named:
            return ranked[:k]
        per_person = [
            [chunk for chunk in ranked if chunk.resume_id == resume_id][:max(3, k // len(named))]
            for resume_id in named
        ]
        # Everyone's best chunk comes first, so the limit never drops a whole person early.
        turns = [chunks[i] for i in range(k) for chunks in per_person if i < len(chunks)]
        return turns[:k if len(named) == 1 else 2 * k]

    def search(self, question: str, k: int, llm: LLM) -> list[Chunk]:
        return self.pick(question, self.rank(question, llm), k)


def _warn(name: str, reason: object) -> None:
    print(f"  warning: {name}: {reason}", file=sys.stderr)


def _read_extracted(input: Path, store: Path) -> dict[str, tuple[dict, list[Page]]]:
    found = {}
    for path in sorted(input.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            jsonschema.validate(record, SCHEMA)
        except (OSError, ValueError, jsonschema.ValidationError):
            _warn(path.name, "not an extracted resume, ignored")
            continue
        source = record["source"]
        pages = cached_pages(store, source["sha256"] or "")
        if pages is None:
            # The original may have moved next to the JSON since extraction.
            original = Path(source["path"])
            if not original.is_file():
                original = input / source["file"]
            try:
                pages = load_document(original, store)
            except LoadError as exc:
                _warn(path.name, f"skipped, its resume cannot be read: {exc}")
                continue
        found[path.stem] = record, pages
    return found


def build_index(input: Path, store: Path, llm: LLM) -> Index:
    resumes = _read_extracted(input, store)
    known = {record["source"]["sha256"] for record, _ in resumes.values()}
    raw = {
        rid: path for rid, path in list_resumes(input).items()
        if rid not in resumes and file_sha256(path) not in known
    }
    if raw:
        llm.count_tokens("ready?")  # a broken model setup stops here, not once per resume
    for resume_id, path in raw.items():
        try:
            pages = load_document(path, store)
        except LoadError as exc:
            _warn(path.name, f"skipped: {exc}")
            continue
        try:
            record = extract_resume(path, llm, store)
        except (LoadError, LLMError) as exc:
            _warn(path.name, f"no structured data, only its text is searchable: {exc}")
            record = empty_record()
        resumes[resume_id] = record, pages

    chunks, texts = [], []
    for resume_id, (record, pages) in resumes.items():
        for chunk in chunk_pages(resume_id, pages):
            chunks.append(chunk)
            # Name and section tell the vector whose experience this is; the stored text stays as printed.
            prefix = "".join(f"{part} | " for part in (record["name"], chunk.section) if part)
            texts.append((prefix + chunk.text)[:EMBED_CHARS])
    if not chunks:
        raise NoIndexError(f"no readable resumes in {input}")
    index = Index(
        records={rid: record for rid, (record, _) in resumes.items()},
        pages={rid: pages for rid, (_, pages) in resumes.items()},
        chunks=chunks,
        vectors=llm.embed(texts),
    )
    _save(index, store, llm.embed_model)
    return index


def _save(index: Index, store: Path, embed_model: str) -> None:
    data = json.dumps({
        "embed_model": embed_model,
        "records": index.records,
        "pages": {rid: [asdict(page) for page in pages] for rid, pages in index.pages.items()},
        "chunks": [asdict(chunk) for chunk in index.chunks],
    })
    store.mkdir(parents=True, exist_ok=True)
    temporary = store / "index.tmp.npz"
    np.savez(temporary, data=np.frombuffer(data.encode(), dtype=np.uint8), vectors=index.vectors)
    os.replace(temporary, store / "index.npz")


def load_index(store: Path, llm: LLM) -> Index:
    path = store / "index.npz"
    if not path.is_file():
        raise NoIndexError("no index yet, first run: python run.py index --input <dir>")
    with np.load(path) as saved:
        data, vectors = json.loads(saved["data"].tobytes()), saved["vectors"]
    if data["embed_model"] != llm.embed_model:
        raise NoIndexError(
            f"the index was built with {data['embed_model']}, not {llm.embed_model}: run index again"
        )
    return Index(
        records=data["records"],
        pages={rid: [Page(**page) for page in pages] for rid, pages in data["pages"].items()},
        chunks=[Chunk(**chunk) for chunk in data["chunks"]],
        vectors=vectors,
    )
