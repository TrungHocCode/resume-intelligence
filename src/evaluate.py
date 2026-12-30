"""Run the whole system on the labeled dataset and score it. See "Evaluation" in README.md."""

from __future__ import annotations

import json
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

from rapidfuzz import fuzz

from src.answer import answer_question, top_chunks
from src.extract import FIELDS, SCALARS, empty_record, extract_resume
from src.index import Chunk, Index, build_index, strip_accents
from src.llm import LLM, LLMError, ROOT
from src.load import LoadError, list_resumes

RESUMES = ROOT / "data" / "resumes"
STORE = ROOT / ".store" / "eval"  # its own store, so an evaluation never touches the user's index
MATCH = 85  # RapidFuzz score from which two texts count as the same
KS = (1, 3, 5)
# The subfields that decide whether two list items are the same item.
ITEM_KEYS = {
    "education": ("institution",),
    "experience": ("company", "title"),
    "projects": ("name",),
    "certifications": ("name",),
}
EXACT = ("start", "end", "date")  # "Feb 2018" and "Feb 2019" look alike but are different


class EvalError(Exception):
    pass


# --- Extraction ---

def _normal(value: object) -> str:
    """Lowercase words only. "+" and "#" stay, so that C, C++ and C# differ."""
    if isinstance(value, list):
        value = " ".join(sorted(map(str, value), key=str.casefold))
    return " ".join(re.findall(r"[\w+#]+", str(value or "").casefold()))


def _similar(pred: object, gold: object) -> float:
    """0 to 100. Two missing values are the same."""
    return fuzz.ratio(_normal(pred), _normal(gold))


def _same_scalar(key: str, pred: str, gold: str) -> bool:
    if key == "phone":
        return re.sub(r"\D", "", pred) == re.sub(r"\D", "", gold)
    if key == "email":
        return "".join(pred.split()).casefold() == "".join(gold.split()).casefold()
    return _normal(pred) == _normal(gold)


def _details(pred: dict, gold: dict, keys: tuple[str, ...]) -> tuple[int, int]:
    """Correct and total subfields of one matched item, without its keys and values missing in both."""
    correct = total = 0
    for name in gold:
        if name in keys or not (pred[name] or gold[name]):
            continue
        total += 1
        if name in EXACT:
            correct += _normal(pred[name]) == _normal(gold[name])
        else:
            correct += _similar(pred[name], gold[name]) >= MATCH
    return correct, total


def _match(field: str, pred: list, gold: list) -> list[tuple[int, int]]:
    """One-to-one pairs of the same item, most similar first."""
    keys = ITEM_KEYS.get(field, ())
    options = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            score = min(_similar(p[key], g[key]) for key in keys) if keys else _similar(p, g)
            if score >= MATCH:
                # Two degrees from one school have equal keys; the other subfields tell them apart.
                correct = _details(p, g, keys)[0] if keys else 0
                options.append((-score, -correct, i, j))
    pairs, used_pred, used_gold = [], set(), set()
    for _, _, i, j in sorted(options):
        if i not in used_pred and j not in used_gold:
            pairs.append((i, j))
            used_pred.add(i)
            used_gold.add(j)
    return pairs


def score_fields(pred: dict, gold: dict) -> dict[str, tuple[int, int, int]]:
    """True positives, false positives and false negatives of each field."""
    scores = {}
    for field in FIELDS:
        p, g = pred[field], gold[field]
        if field in SCALARS:
            found = int(bool(p and g) and _same_scalar(field, p, g))
            scores[field] = found, int(bool(p)) - found, int(bool(g)) - found
        else:
            found = len(_match(field, p, g))
            scores[field] = found, len(p) - found, len(g) - found
    return scores


def score_details(pred: dict, gold: dict) -> dict[str, tuple[int, int]]:
    """Correct and total other subfields (dates, descriptions...) of the matched items."""
    scores = {}
    for field, keys in ITEM_KEYS.items():
        pairs = [_details(pred[field][i], gold[field][j], keys) for i, j in _match(field, pred[field], gold[field])]
        scores[field] = sum(c for c, _ in pairs), sum(t for _, t in pairs)
    return scores


# --- Retrieval ---

def recall_at_k(ranked: list[tuple[str, int]], gold: set[tuple[str, int]], k: int) -> float:
    """Share of the gold pages among the first k different pages."""
    return len(gold & set(list(dict.fromkeys(ranked))[:k])) / len(gold)


def reciprocal_rank(ranked: list[tuple[str, int]], gold: set[tuple[str, int]]) -> float:
    for rank, page in enumerate(dict.fromkeys(ranked), 1):
        if page in gold:
            return 1 / rank
    return 0.0


def evidence_found(sent: list[Chunk], sources: list[dict]) -> float | None:
    """Share of the labeled proofs in the pieces sent to the model. Finding the right page is not enough
    when a page has many pieces. Spaces are ignored because PDF text can break words."""
    def squeeze(text: str) -> str:
        return "".join(strip_accents(text).casefold().split())

    proofs = [source for source in sources if "evidence" in source]
    if not proofs:
        return None
    return sum(
        any(c.resume_id == p["resume_id"] and squeeze(p["evidence"]) in squeeze(c.text) for c in sent) for p in proofs
    ) / len(proofs)


# --- Answers ---

def _find(fact: str, text: str) -> int:
    """Where a whole word or phrase starts in the text, or -1."""
    def simple(value: str) -> str:
        value = re.sub(r"(?<=\d),(?=\d{3})", "", strip_accents(value).casefold())
        return " ".join(value.split())

    match = re.search(rf"(?<![\w+#]){re.escape(simple(fact))}(?![\w+#])", simple(text))
    return match.start() if match else -1


def answer_correct(answer: str, key_facts: list[list[str]]) -> bool:
    """Every key fact appears in one of its accepted wordings."""
    return all(any(_find(wording, answer) >= 0 for wording in wordings) for wordings in key_facts)


def _named(answer: str, names: list[str]) -> list[str]:
    """The names that appear in the answer, in the order they appear."""
    places = {name: _find(name, answer) for name in names if name}
    return sorted((name for name, place in places.items() if place >= 0), key=places.get)


def question_correct(answer: str, label: dict, names: dict[str, str | None]) -> bool:
    """Key facts, plus a check that the answer picks the right person or thing.

    shortcut: the choice named first counts as the pick, so "X has 3, but Y has 6" is judged wrong
    when Y is right; use a validated judge if hand checks show this happens often.
    """
    if not answer_correct(answer, label["key_facts"]):
        return False
    if "choices" in label:
        return _named(answer, label["choices"])[:1] == label["choices"][:1]
    if label["type"] in ("multi", "count", "job_fit"):
        right = {names.get(source["resume_id"]) for source in label["sources"]}
        named = _named(answer, list(dict.fromkeys(names.values())))
        return set(named[:1] if label["type"] == "job_fit" else named) <= right
    return True


# --- Reports ---

def _mean(values: list) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _by(rows: list[dict], key: str, report) -> dict:
    return {value: report([r for r in rows if r[key] == value]) for value in sorted({r[key] for r in rows})}


def _extraction_report(rows: list[dict]) -> dict:
    report = {}
    for field in [*FIELDS, "all_fields"]:
        fields = FIELDS if field == "all_fields" else [field]
        tp, fp, fn = (sum(row["scores"][f][i] for row in rows for f in fields) for i in range(3))
        report[field] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        }
        if field in ITEM_KEYS:
            correct, total = (sum(row["details"][field][i] for row in rows) for i in range(2))
            report[field]["other_subfields_correct"] = _ratio(correct, total)
    return report


def _retrieval_report(rows: list[dict]) -> dict:
    rows = [row for row in rows if row["answerable"]]
    return {
        "questions": len(rows),
        "evidence_found": _mean([row["evidence"] for row in rows if row.get("evidence") is not None]),
        "evidence_questions": sum(row.get("evidence") is not None for row in rows),
        "words_sent": _mean([row["words_sent"] for row in rows if row.get("evidence") is not None]),
        **{
            method: {
                **{f"recall@{k}": _mean([recall_at_k(r[method], r["gold"], k) for r in rows]) for k in KS},
                "mrr": _mean([reciprocal_rank(r[method], r["gold"]) for r in rows]),
            }
            for method in ("system", "vector_only")
        },
    }


def _qa_report(rows: list[dict]) -> dict:
    yes = [row for row in rows if row["answerable"]]
    no = [row for row in rows if not row["answerable"]]
    citations = [ok for row in rows for ok in row["citations_ok"]]
    return {
        "answerable_questions": len(yes),
        "answer_correctness": _mean([row["correct"] for row in yes]),
        "citations": len(citations),
        "citation_accuracy": _mean(citations),
        # One answer with many citations cannot dominate this one.
        "citation_accuracy_per_question": _mean([sum(r["citations_ok"]) / len(r["citations_ok"]) for r in rows if r["citations_ok"]]),
        "unanswerable_questions": len(no),
        "correct_refusal_rate": _mean([row["correct"] for row in no]),
        "wrong_refusal_rate": _mean([row["refused"] for row in yes]),
    }


def _seconds(values: list[float]) -> dict:
    return {
        "count": len(values), "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2), "max": round(max(values), 2),
    }


# --- The run ---

def _read_labels(labels: Path, resumes: dict[str, Path], folder: Path) -> tuple[dict, list[dict]]:
    try:
        ie = json.loads((labels / "ie_gold.json").read_text(encoding="utf-8"))
        lines = (labels / "qa_gold.jsonl").read_text(encoding="utf-8").splitlines()
        qa = [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError) as exc:
        raise EvalError(f"cannot read the labels in {labels}: {exc}") from exc
    used = set(ie) | {source["resume_id"] for q in qa for source in q["sources"]}
    if unknown := sorted(used - set(resumes)):
        raise EvalError(f"labels name resumes that are not in {folder}: {', '.join(unknown)}")
    return ie, qa


def _extract_all(resumes: dict[str, Path], llm: LLM) -> tuple[dict[str, dict], list[float], list[str]]:
    records, seconds, failed = {}, [], []
    for number, (resume_id, path) in enumerate(resumes.items(), 1):
        print(f"[{number}/{len(resumes)}] reading {path.name}", file=sys.stderr)
        start = time.perf_counter()
        try:
            records[resume_id] = extract_resume(path, llm, STORE)
        except (LoadError, LLMError) as exc:
            print(f"  warning: {path.name} counts as an empty record: {exc}", file=sys.stderr)
            records[resume_id] = empty_record()
            failed.append(resume_id)
        seconds.append(time.perf_counter() - start)
    return records, seconds, failed


def _ask(label: dict, index: Index, llm: LLM, job: str) -> dict:
    """One question's answer and everything needed to score it."""
    row = {key: label[key] for key in ("id", "type", "split", "question", "answerable")}
    row["expected"], row["gold"] = label["answer"], {(s["resume_id"], s["page"]) for s in label["sources"]}
    start = time.perf_counter()
    try:
        reply = answer_question(label["id"], label["question"], index, llm, job)
        row["seconds"] = time.perf_counter() - start
        ranked = index.rank(label["question"], llm)
        by_meaning = index.rank_by_meaning(label["question"], llm)
    except LLMError as exc:
        print(f"  warning: question {label['id']} failed: {exc}", file=sys.stderr)
        # A crash is never a right answer, not even for a question that should be refused.
        return {**row, "failed": True, "answer": "", "citations": [], "citations_ok": [], "refused": False,
                "correct": False, "system": [], "vector_only": []}
    chosen = index.pick(label["question"], ranked, len(ranked))
    sent = top_chunks(label["question"], ranked, index)
    names = {resume_id: record["name"] for resume_id, record in index.records.items()}
    refused = not reply["answerable"]
    if label["answerable"]:
        correct = not refused and question_correct(reply["answer"], label, names)
    else:
        correct = refused
    return {
        **row, "failed": False, "answer": reply["answer"], "refused": refused, "correct": correct,
        "citations": reply["citations"],
        "citations_ok": [(c["resume_id"], c["page"]) in row["gold"] for c in reply["citations"]],
        "evidence": evidence_found(sent, label["sources"]),
        "words_sent": sum(len(chunk.text.split()) for chunk in sent),
        "system": [(chunk.resume_id, chunk.page) for chunk in chosen],
        "vector_only": [(chunk.resume_id, chunk.page) for chunk in by_meaning],
    }


def run_eval(labels: Path, output: Path, split: str = "all", folder: Path | None = None) -> dict:
    folder = folder or RESUMES
    resumes = list_resumes(folder)
    ie, qa = _read_labels(labels, resumes, folder)
    for label in qa:
        # A question about any held-out resume is held out too.
        held_out = any(ie.get(s["resume_id"], {}).get("split") == "test" for s in label["sources"])
        label["split"] = "test" if held_out else "dev"
    if split != "all":
        ie = {resume_id: label for resume_id, label in ie.items() if label["split"] == split}
        qa = [label for label in qa if label["split"] == split]

    shutil.rmtree(STORE, ignore_errors=True)  # nothing may be reused, or the times would be wrong
    job = ROOT / "job_description.md"
    with LLM() as llm:
        llm.count_tokens("ready?")  # a broken model setup stops here, not once per resume
        # Every resume is read, scored or not: questions search all of them.
        records, read_seconds, unread = _extract_all(resumes, llm)
        start = time.perf_counter()
        index = build_index(folder, STORE, llm)
        index_seconds = time.perf_counter() - start
        job_text = job.read_text(encoding="utf-8") if job.is_file() else ""
        answers = []
        for number, label in enumerate(qa, 1):
            print(f"[{number}/{len(qa)}] asking {label['id']}", file=sys.stderr)
            answers.append(_ask(label, index, llm, job_text))

    extracted = [
        {
            "id": resume_id, "split": label["split"], "input_type": label["input_type"],
            "scores": score_fields(records[resume_id], label["fields"]),
            "details": score_details(records[resume_id], label["fields"]),
            "extracted": records[resume_id], "expected": label["fields"],
        }
        for resume_id, label in ie.items()
    ]
    metrics = {
        "split": split,
        "models": {"chat": llm.chat_model, "embedding": llm.embed_model, "context_tokens": llm.ctx_size},
        "labels": {
            "resumes": len(ie), "resumes_unchecked": sum(not x.get("checked") for x in ie.values()),
            "questions": len(qa), "questions_unchecked": sum(not x.get("checked") for x in qa),
        },
        "failures": {"resumes": unread, "questions": [row["id"] for row in answers if row["failed"]]},
        "extraction": {
            "all": _extraction_report(extracted),
            "by_input_type": _by(extracted, "input_type", _extraction_report),
            "by_split": _by(extracted, "split", _extraction_report),
        },
        "retrieval": {"all": _retrieval_report(answers), "by_split": _by(answers, "split", _retrieval_report)},
        "qa": {
            "all": _qa_report(answers),
            "by_type": _by(answers, "type", _qa_report),
            "by_split": _by(answers, "split", _qa_report),
        },
        "seconds": {
            "extract_per_resume": _seconds(read_seconds),
            "index_after_extract": round(index_seconds, 2),
            "ask_per_question": _seconds([row["seconds"] for row in answers if not row["failed"]] or [0.0]),
        },
    }
    _write(output, metrics)
    _write(STORE / "details.json", {"extraction": extracted, "answers": answers})
    return metrics


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, default=sorted)  # default: sets of gold pages
    path.write_text(text + "\n", encoding="utf-8")
