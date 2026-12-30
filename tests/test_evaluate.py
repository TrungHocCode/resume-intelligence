import json

import pytest

from src import evaluate
from src.evaluate import (
    EvalError, answer_correct, evidence_found, question_correct, recall_at_k, reciprocal_rank, run_eval,
    score_details, score_fields,
)
from src.index import Chunk

A1, B1, C1, D1 = ("a", 1), ("b", 1), ("c", 1), ("d", 1)


def job(company, title, start=None, end=None, description=None):
    return {"company": company, "title": title, "start": start, "end": end, "description": description}


def test_skills_are_counted_one_by_one(record):
    scores = score_fields(record(skills=["python", "SQL", "Java"]), record(skills=["Python", "SQL", "Go"]))
    assert scores["skills"] == (2, 1, 1)


def test_similar_skills_are_different_skills(record):
    pred = record(skills=["C", "Java", "MySQL"])
    assert score_fields(pred, record(skills=["C++", "JavaScript", "SQL"]))["skills"] == (0, 3, 3)


def test_one_gold_job_matches_only_one_prediction(record):
    pred = record(experience=[job("Acme", "Engineer"), job("ACME", "Engineer")])
    assert score_fields(pred, record(experience=[job("Acme", "Engineer")]))["experience"] == (1, 1, 0)


def test_a_job_needs_the_right_company_and_title(record):
    gold = record(experience=[job("Mesa Software", "Senior Software Engineer")])
    assert score_fields(record(experience=[job("Mesa Software", "Software Engineer")]), gold)["experience"] == (0, 1, 1)
    assert score_fields(record(experience=[job(None, "Senior Software Engineer")]), gold)["experience"] == (0, 1, 1)


def test_single_values(record):
    gold = record(email="a.b@x.com", phone="+63 2 5550 0125")
    scores = score_fields(record(name="Ann", email="A.B@x.com", phone="(63) 2-5550-0125"), gold)
    assert (scores["name"], scores["email"], scores["phone"]) == ((0, 1, 0), (1, 0, 0), (1, 0, 0))
    assert score_fields(record(), record())["name"] == (0, 0, 0)
    assert score_fields(record(), gold)["email"] == (0, 0, 1)
    assert score_fields(record(email="ab@x.com"), gold)["email"] == (0, 1, 1)


def test_details_of_matched_items(record):
    gold = record(experience=[job("Acme", "Engineer", "Feb 2019", "Present", "Built the billing system.")])
    pred = record(experience=[job("Acme", "Engineer", "Feb 2018", "present", "Built the biling system")])
    # One digit makes a date wrong; one missing letter does not make a description wrong.
    assert score_details(pred, gold)["experience"] == (2, 3)


def test_two_degrees_of_one_school_match_the_right_way(record):
    def degree(name, end):
        return {"institution": "Rio College", "degree": name, "field": None, "start": None, "end": end}

    gold = record(education=[degree("BSc", "2015"), degree("MSc", "2017")])
    pred = record(education=[degree("MSc", "2017"), degree("BSc", "2015")])
    assert score_fields(pred, gold)["education"] == (2, 0, 0)
    assert score_details(pred, gold)["education"] == (4, 4)


def test_retrieval_metrics():
    ranked, gold = [A1, B1, C1], {B1, D1}
    assert recall_at_k(ranked, gold, 1) == 0
    assert recall_at_k(ranked, gold, 3) == 0.5
    assert reciprocal_rank(ranked, gold) == 0.5
    assert reciprocal_rank([A1], gold) == 0


def test_two_chunks_of_one_page_count_once():
    assert recall_at_k([A1, A1, B1], {B1}, 2) == 1
    assert reciprocal_rank([A1, A1, B1], {B1}) == 0.5


def test_key_facts():
    facts = [["5 years", "five years"]]
    assert answer_correct("She has Five  years of experience.", facts)
    assert not answer_correct("She has 15 years of experience.", facts)
    assert not answer_correct("They know C++.", [["C"]])
    assert answer_correct("Nguyễn Minh Anh spent 600000 euros.", [["nguyen minh anh"], ["600,000"]])
    assert not answer_correct("Only Tableau.", [["Tableau"], ["Excel"]])


NAMES = {"a": "Ann Lee", "b": "Bo Diaz", "c": "Cy Roth", "d": "Ann Lee"}


def label(type, facts, sources=(), **more):
    return {"type": type, "answer": "", "key_facts": facts, "sources": [{"resume_id": s, "page": 1} for s in sources], **more}


def test_a_list_answer_must_not_name_extra_people():
    question = label("multi", [["Ann Lee"]], ["a"])
    assert question_correct("Ann Lee does.", question, NAMES)  # two people share this name
    assert not question_correct("Ann Lee and Bo Diaz do.", question, NAMES)


def test_a_comparison_must_pick_the_right_person():
    question = label("comparison", [["6"], ["3"]], ["a", "b"], choices=["Ann Lee", "Bo Diaz"])
    assert question_correct("Ann Lee leads 6 people, Bo Diaz 3.", question, NAMES)
    assert not question_correct("Bo Diaz leads more: 3 people against 6 for Ann Lee.", question, NAMES)
    assert not question_correct("The first one, 6 against 3.", question, NAMES)


def test_naming_the_right_choice_only_in_passing_is_wrong():
    question = label("single", [["Baker"]], ["a"], choices=["Baker", "Cook"])
    assert question_correct("Ann Lee started as a baker, then became a cook.", question, NAMES)
    assert not question_correct("The first job was cook, before the later job as a baker.", question, NAMES)


def test_a_job_fit_answer_must_name_a_right_person_first():
    question = label("job_fit", [["Ann Lee", "Bo Diaz"]], ["a", "b"])
    assert question_correct("Bo Diaz, ahead of Cy Roth.", question, NAMES)
    assert not question_correct("Cy Roth, ahead of Bo Diaz.", question, NAMES)


@pytest.fixture
def setup(tmp_path, monkeypatch, llm, record):
    """Two one-page resumes: `one` is dev, `two` is test."""
    from src.load import Page

    texts = {"one": "Ann Lee\nWelder at Acme", "two": "Bo Diaz\nBaker at Crumb"}
    files = {name: tmp_path / f"{name}.pdf" for name in texts}
    for name, path in files.items():
        path.write_text(name)
    pages = lambda path, store, read_image: [Page(1, texts[path.stem], "text")]  # noqa: E731
    monkeypatch.setattr("src.extract.load_document", pages)
    monkeypatch.setattr("src.index.load_document", pages)
    monkeypatch.setattr(evaluate, "RESUMES", tmp_path)
    monkeypatch.setattr(evaluate, "STORE", tmp_path / "store")
    monkeypatch.setattr(evaluate, "LLM", lambda: llm)
    type(llm).__enter__ = lambda self: self
    type(llm).__exit__ = lambda self, *exc: None

    gold = {
        "one": record(name="Ann Lee", skills=["Welding"]),
        "two": record(name="Bo Diaz"),
    }
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "ie_gold.json").write_text(json.dumps({
        "one": {"split": "dev", "input_type": "text", "checked": True, "fields": gold["one"]},
        "two": {"split": "test", "input_type": "text", "checked": False, "fields": gold["two"]},
    }))
    questions = [
        {"id": "q1", "question": "What does Ann Lee do?", "answerable": True, "checked": False,
         **label("single", [["welder"]], ["one"])},
        {"id": "q2", "question": "What does Bo Diaz do?", "answerable": True, "checked": True,
         **label("single", [["baker"]], ["two"])},
        {"id": "q3", "question": "Who can fly?", "answerable": False, "checked": False,
         **label("unanswerable", [])},
        {"id": "q4", "question": "Who can swim?", "answerable": False, "checked": False,
         **label("unanswerable", [])},
    ]
    (labels / "qa_gold.jsonl").write_text("\n".join(map(json.dumps, questions)))
    llm.gold = gold
    return labels, tmp_path / "out" / "metrics.json"


def reply(answer, resume_id=None, quote=""):
    citations = [{"resume_id": resume_id, "quote": quote}] if resume_id else []
    return {"citations": citations, "answerable": bool(resume_id), "answer": answer}


def test_run_eval(setup, llm):
    labels, output = setup
    llm.replies = [
        llm.gold["one"], {**llm.gold["two"], "name": "Bob Diaz"},
        reply("Ann Lee is a welder.", "one", "Welder at Acme"),
        reply("Bo Diaz is a baker.", "one", "Ann Lee"),  # right answer, wrong citation
        reply(""),
        evaluate.LLMError("crashed"),  # a crash must not count as a correct refusal
    ]
    metrics = run_eval(labels, output)
    assert metrics == json.loads(output.read_text(encoding="utf-8"))
    assert metrics["labels"] == {"resumes": 2, "resumes_unchecked": 1, "questions": 4, "questions_unchecked": 3}
    extraction = metrics["extraction"]["all"]
    assert extraction["name"] == {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert extraction["email"]["f1"] is None  # nothing to find and nothing found
    assert metrics["extraction"]["by_split"]["dev"]["name"]["f1"] == 1
    qa = metrics["qa"]["all"]
    assert (qa["answer_correctness"], qa["citation_accuracy"]) == (1, 0.5)
    assert qa["citation_accuracy_per_question"] == 0.5
    assert (qa["correct_refusal_rate"], qa["wrong_refusal_rate"]) == (0.5, 0)
    assert metrics["failures"] == {"resumes": [], "questions": ["q4"]}
    assert metrics["retrieval"]["all"]["system"]["recall@1"] == 1


def test_dev_split_leaves_test_files_unscored(setup, llm):
    labels, output = setup
    llm.replies = [llm.gold["one"], llm.gold["two"], reply("Bo Diaz is a baker.", "two", "Baker at Crumb"),
                   reply(""), reply("")]
    metrics = run_eval(labels, output, "dev")
    assert metrics["labels"]["resumes"] == 1 and metrics["labels"]["questions"] == 3
    assert list(metrics["extraction"]["by_split"]) == ["dev"]
    assert not any("Bo Diaz do" in prompt for prompt in llm.prompts)  # q2 is about a test file
    qa = metrics["qa"]["all"]
    assert (qa["answer_correctness"], qa["correct_refusal_rate"]) == (0, 1)


def test_labels_for_an_unknown_resume_stop_the_run(setup, llm):
    labels, output = setup
    (labels / "ie_gold.json").write_text('{"three": {"fields": {}}}')
    with pytest.raises(EvalError, match="three"):
        run_eval(labels, output)
    (labels / "qa_gold.jsonl").write_text("{broken")
    with pytest.raises(EvalError):
        run_eval(labels, output)
    (labels / "qa_gold.jsonl").unlink()
    with pytest.raises(EvalError):
        run_eval(labels, output)


def test_evidence_must_be_in_a_piece_that_was_sent():
    sent = [Chunk("ann", 1, "Likes ch ess\nand tea"), Chunk("bob", 1, "Won a prize")]
    assert evidence_found(sent, [{"resume_id": "ann", "page": 1, "evidence": "Chess and"}]) == 1
    assert evidence_found(sent, [{"resume_id": "ann", "page": 1, "evidence": "prize"}]) == 0  # someone else's
    assert evidence_found(sent, [{"resume_id": "ann", "page": 1}]) is None
