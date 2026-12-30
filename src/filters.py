"""Counting and number questions: the model names the filter, code applies it to every resume."""

from __future__ import annotations

import operator
import re
from datetime import date

from src.index import Index
from src.load import strip_accents
from src.llm import LLM
from src.load import Page

# Only these questions pay for the extra model call. Everything else is answered from search.
COUNTING = re.compile(
    r"\bhow many\b|\bnumber of\b|\bcount\b|\d|[<>]|\b(at (least|most)|(more|less|fewer) than|above|below|over|under)\b",
    re.IGNORECASE,
)
# The model drops "or" and "not" from these questions, so they go to search. "3 years or more" is fine.
UNSUPPORTED = re.compile(
    r"\bor\b(?! (more|higher|above|over|better|later|newer|less|lower|below|under|fewer|earlier|older|equal)\b)"
    r"|\bnot\b|n['\u2019]t\b|\b(dont|doesnt|without|except)\b",
    re.IGNORECASE,
)
COMPARE = {
    "more_than": operator.gt, "at_least": operator.ge, "less_than": operator.lt, "at_most": operator.le,
    "exactly": operator.eq,
}
NUMBERS = {
    "gpa": "a GPA",
    "years_of_experience": "work dates",
    "certification_count": "certifications",
    "graduation_year": "a finished degree with its year",
    "degree_level": "a degree of a known level",
}
TEXTS = ("skill", "certification_name", "education", "current_job")
LEVELS = {"bachelor": 1, "master": 2, "doctorate": 3}
LEVEL_WORDS = {  # the first match wins, so "MBA" is not read as a bachelor's degree
    3: r"\bph\.?\s?d|\bdoctor",
    2: r"\bmaster|\bm\.?\s?(sc|s|a|eng|ba|tech|phil)\b",
    1: r"\bbachelor|\bb\.?\s?(sc|s|a|eng|com|tech|ba)\b",
}
ONGOING = re.compile(r"present|now|today|current|ongoing", re.IGNORECASE)
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_NUMBER = r"\d{1,3}(?:[.,]\d+)?"
GPA = re.compile(
    rf"\bC?GPA\b\W{{0,3}}(?:of\s+)?({_NUMBER})(?![\d.,]*\s*scale)(?:\s*(?:/|out of)\s*({_NUMBER}))?"
    rf"|({_NUMBER})\s*/\s*({_NUMBER})\s*C?GPA\b",
    re.IGNORECASE,
)

PROMPT = """You turn a recruiter's question about a set of resumes into a filter. Do not answer it.
kind:
- count: asks how many candidates meet the conditions
- list: asks which candidates meet the conditions
- total: asks only how many resumes or candidates there are, without any condition
- other: anything else, such as a best, highest or oldest candidate, a fit for a job, or a fact about one person
conditions: every condition a candidate must meet, one item each.
Number fields: gpa, years_of_experience (total years of work), certification_count, graduation_year.
Their op is one of:
- more_than: more than, over, above, >, after a year
- at_least: at least, or more, or higher, >=, since a year
- less_than: less than, under, below, <, before a year
- at_most: at most, or less, <=
- exactly: exactly, =, in a year
- stated: the resume only has to state it (value 0)
degree_level: bachelor, master or doctorate, with op exactly, or at_least for "or higher".
Text fields, with a short value in the singular:
- skill: one skill, tool, programming language or spoken language
- certification_name
- education: a school or a field of study
- current_job: a job title
- unsupported: any other condition, such as a place, age, salary, employer or willingness
Examples:
"How many people have 4 years of experience or more and use Excel?" -> count: years_of_experience at_least 4; skill Excel
"Who finished their studies after 2012?" -> list: graduation_year more_than 2012
"How many accountants are there?" -> count: current_job accountant
"How many candidates live in Spain?" -> count: unsupported Spain"""


def _condition(field: list[str], op: list[str] | None, value: dict) -> dict:
    properties = {"field": {"type": "string", "enum": field}, "value": value}
    if op:
        properties = {"field": properties["field"], "op": {"type": "string", "enum": op}, "value": value}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["count", "list", "total", "other"]},
        "conditions": {
            "type": "array",
            "maxItems": 5,
            "items": {"anyOf": [
                _condition([field for field in NUMBERS if field != "degree_level"], [*COMPARE, "stated"], {"type": "number"}),
                _condition(["degree_level"], ["exactly", "at_least"], {"type": "string", "enum": list(LEVELS)}),
                _condition([*TEXTS, "unsupported"], None, {"type": "string", "maxLength": 60}),
            ]},
        },
    },
    "required": ["kind", "conditions"],
    "additionalProperties": False,
}

Found = tuple[float, str, list[str]]  # value, how the answer shows it, texts that prove it


def _month(text: str | None, today: date) -> int | None:
    """Months since year 0, or None. A year alone counts from its January."""
    if not text:
        return None
    if ONGOING.search(text):
        return today.year * 12 + today.month - 1
    year = re.search(r"(?<!\d)(?:19|20)\d\d(?!\d)", text)
    if not year:
        return None
    rest = (text[:year.start()] + " " + text[year.end():]).lower()
    name = re.search("|".join(MONTHS), rest)
    number = re.search(r"\d{1,2}", rest)
    month = MONTHS.index(name.group()) + 1 if name else int(number.group()) if number else 1
    return int(year.group()) * 12 + min(max(month, 1), 12) - 1


def _share(value: str, scale: str | None) -> float:
    """A GPA as a share of its scale. Without a scale, the smallest usual one that fits."""
    number = float(value.replace(",", "."))
    top = float(scale.replace(",", ".")) if scale else next((s for s in (4, 5, 10) if number <= s), 100)
    return number / (top or 1)


def _line(item: dict, *keys: str) -> str:
    return ", ".join(item[key] for key in keys if item[key])


def _numbers(field: str, record: dict, pages: list[Page], today: date) -> list[Found]:
    """Every value the resume states for a number field."""
    if field == "gpa":
        return [
            (_share(m[1] or m[3], m[2] or m[4]), " ".join(m[0].split()), [m[0]])
            for page in pages for m in GPA.finditer(page.text)
        ]
    if field == "certification_count":
        names = [item["name"] for item in record["certifications"] if item["name"]]
        return [(len(names), ", ".join(names) or "none listed", names)]
    if field == "years_of_experience":
        spans = []
        for job in record["experience"]:
            start, end = _month(job["start"], today), _month(job["end"], today)
            if start is not None and end is not None and start <= end:
                spans.append((start, end, _line(job, "title", "company", "start", "end")))
        if not spans:
            return []
        worked = {month for start, end, _ in spans for month in range(start, end)}  # overlaps count once
        return [(len(worked) / 12, f"about {len(worked) / 12:.1f} years", [min(spans)[2]])]
    found = []
    for item in record["education"]:
        proof = [_line(item, "degree", "field", "institution", "end")]
        if field == "degree_level":
            level = next((n for n, words in LEVEL_WORDS.items() if re.search(words, item["degree"] or "", re.I)), None)
            if level:
                found.append((level, item["degree"], proof))
        elif not ONGOING.search(item["end"] or ""):
            month = _month(item["end"] or item["start"], today)
            if month is not None and month <= today.year * 12 + today.month - 1:  # a later date is only expected
                found.append((month // 12, str(month // 12), proof))
    return found


def _wanted(field: str, value: float | str, question: str) -> float | None:
    """The number to compare with, or None if the model made it up."""
    if field == "degree_level":
        return LEVELS[value]
    digits = [float(number.replace(",", ".")) for number in re.findall(r"\d+(?:[.,]\d+)?", question)]
    if digits and value not in digits:
        return None
    if field == "gpa":
        scale = re.search(rf"(?:/|out of)\s*({_NUMBER})", question)
        return _share(str(value), scale and scale[1])
    return value


def _mention(value: str, text: str) -> str | None:
    """The line of the text that has the value as whole words. PDF text can have stray spaces inside words."""
    plain, letters = strip_accents(text), "".join(strip_accents(value).split())
    spaced = r"\s*".join(map(re.escape, letters))
    matches = re.finditer(rf"(?<![\w+#]){spaced}(?![\w+#])", plain, re.IGNORECASE) if letters else ()
    # "Go" and "R" are skills, "go" and "r" are not.
    match = next((m for m in matches if len(letters) > 2 or not m[0].islower()), None)
    if not match:
        return None
    start, end = plain.rfind("\n", 0, match.start()) + 1, plain.find("\n", match.end())
    return " ".join(plain[start:None if end < 0 else end].split())


def _texts(field: str, value: str, record: dict, pages: list[Page]) -> list[str]:
    """Texts that prove a text condition, or an empty list."""
    if field == "skill":
        lines = (_mention(value, page.text) for page in pages)
        return [line for line in lines if line][:1]
    if field == "certification_name":
        return [item["name"] for item in record["certifications"] if _mention(value, item["name"] or "")]
    if field == "education":
        items = [_line(item, "degree", "field", "institution", "end") for item in record["education"]]
        return [item for item in items if _mention(value, item)]
    jobs = record["experience"]
    now = [job for job in jobs if ONGOING.search(job["end"] or "")] or jobs[:1]
    return [_line(job, "title", "company", "start", "end") for job in now if _mention(value, job["title"] or "")]


def filter_answer(question: str, index: Index, llm: LLM, today: date | None = None) -> tuple[str, list[tuple[str, str]]] | None:
    """The answer and its (resume_id, text) proofs, or None when search should answer instead."""
    if not COUNTING.search(question) or UNSUPPORTED.search(question) or index.named_in(question):
        return None
    today = today or date.today()
    request = llm.chat_json(PROMPT, f"Question: {question}", SCHEMA, 300)
    kind, conditions = request["kind"], request["conditions"]
    total = len(index.records)
    if kind == "total" and not conditions:
        return f"There are {total} resumes.", []
    if kind not in ("count", "list") or not conditions:
        return None
    wanted = []
    for condition in conditions:
        field, op, value = condition["field"], condition.get("op"), condition["value"]
        if field == "graduation_year" and op == "more_than" and re.search(r"\bsince\b", question, re.IGNORECASE):
            op = "at_least"  # the model reads "since 2018" as "after 2018"
        number = _wanted(field, value, question) if op in COMPARE else None
        if field == "unsupported" or (op in COMPARE and number is None):
            return None
        wanted.append((field, op, value, number))

    matches: dict[str, tuple[list[str], list[str]]] = {}
    silent = dict.fromkeys((field for field, *_ in wanted if field in NUMBERS), 0)
    unmentioned = {value for field, _, value, _ in wanted if field in TEXTS}
    stated: list[tuple[str, str, list[str]]] = []
    for resume_id, record in index.records.items():
        pages, shown, proofs, fits = index.pages[resume_id], [], [], True
        for field, op, value, number in wanted:
            if field in TEXTS:
                proof = _texts(field, value, record, pages)
                fits = fits and bool(proof)
                if proof:
                    unmentioned.discard(value)
                proofs += proof
                if field != "skill":
                    shown += proof
                continue
            found = _numbers(field, record, pages, today)
            silent[field] += not found
            stated += [(resume_id, text, proof) for _, text, proof in found]
            right = [item for item in found if (item[0] if op == "stated" else COMPARE[op](item[0], number))]
            fits = fits and bool(right)
            for _, text, proof in right:
                shown.append(text)
                proofs += proof
        if fits:
            matches[resume_id] = shown, proofs

    rule = " and ".join(
        f"{'mentions' if field == 'skill' else field.replace('_', ' ')} \"{value}\"" if field in TEXTS
        else f"{field.replace('_', ' ')} {op.replace('_', ' ')}" + (f" {value}" if op in COMPARE else "")
        for field, op, value, _ in wanted
    )
    names = [record["name"] for record in index.records.values()]

    def person(resume_id: str, details: list[str]) -> str:
        name = index.records[resume_id]["name"] or resume_id
        details = [resume_id] * (names.count(name) > 1) + details
        return f"{name} ({'; '.join(details)})" if details else name

    notes = "".join(
        f" {count} of {total} do not state {NUMBERS[field]}." for field, count in silent.items() if count
    )
    if matches:
        people = ", ".join(person(rid, shown) for rid, (shown, _) in matches.items())
        answer = f"{len(matches)} of {total} resumes match ({rule}): {people}.{notes}"
        return answer, [(rid, proof) for rid, (_, proofs) in matches.items() for proof in proofs]
    # Nobody mentions one of the words: search may still find it in other words.
    if unmentioned or not stated:
        return None
    answer, shown = f"None of the {total} resumes match ({rule}).{notes}", stated if len(stated) <= 3 else []
    if shown:
        answer += " Stated: " + ", ".join(person(rid, [text]) for rid, text, _ in shown) + "."
    return answer, [(rid, proof) for rid, _, proofs in shown for proof in proofs]
