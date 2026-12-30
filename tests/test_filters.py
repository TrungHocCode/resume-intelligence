from datetime import date

import pytest

from src.answer import answer_question
from src.filters import _mention, _month, _numbers, filter_answer
from src.index import Index
from src.load import Page

TODAY = date(2026, 12, 30)


def job(title, start, end):
    return {"company": "Acme", "title": title, "start": start, "end": end, "description": None}


def degree(name, end, start=None):
    return {"institution": "Oslo College", "degree": name, "field": None, "start": start, "end": end}


def ask(*conditions, kind="count"):
    keys = {2: ("field", "value"), 3: ("field", "op", "value")}
    return {"kind": kind, "conditions": [dict(zip(keys[len(c)], c)) for c in conditions]}


@pytest.fixture
def index(record):
    people = {
        "ann": (record(name="Ann Lee", education=[degree("BSc", "2019")], experience=[job("Welder", "2016", "Present")]),
                "Ann Lee\nWelder, Acme, 2016 - Present\nBSc, Oslo College, 2019\nGPA 3.5/4.0\nSkills: Go, C++"),
        "bob": (record(name="Bob Ray", education=[degree("MSc", "Jun 2027")], experience=[job("Cook", "05.2024", "now")]),
                "Bob Ray\nCook, Acme, 05.2024 - now\nMSc, Oslo College, Jun 2027\nCGPA: 9.2 out of 10\nReady to go. C"),
        "cat": (record(name="Cat Orr"), "Cat Orr\nBerlin"),
    }
    return Index(records={rid: rec for rid, (rec, _) in people.items()},
                 pages={rid: [Page(1, text, "text")] for rid, (_, text) in people.items()}, chunks=[], vectors=None)


def run(index, llm, reply, question="How many candidates?"):
    llm.replies = [reply]
    return filter_answer(question, index, llm, TODAY)


def test_gpas_on_different_scales_are_compared(index, llm):
    answer, proofs = run(index, llm, ask(("gpa", "more_than", 3.6)))
    assert answer.startswith("1 of 3 resumes match (gpa more than 3.6): Bob Ray (CGPA: 9.2 out of 10). 1 of 3 do not state a GPA.")
    assert proofs == [("bob", "CGPA: 9.2 out of 10")]
    assert run(index, llm, ask(("gpa", "more_than", 3.0)))[0].startswith("2 of 3")
    assert run(index, llm, ask(("gpa", "stated", 0)))[0].startswith("2 of 3")


def test_nobody_reaches_the_number(index, llm):
    answer, proofs = run(index, llm, ask(("gpa", "more_than", 3.9)))
    assert answer.startswith("None of the 3 resumes") and "Ann Lee (GPA 3.5/4.0)" in answer
    assert [rid for rid, _ in proofs] == ["ann", "bob"]


@pytest.mark.parametrize("text, expected", [
    ("GPA (4.0 scale): 3.5", []), ("3.8/4.0 GPA", [0.95]), ("GPA 3,2 / 4", [0.8]), ("GPA: 85", [0.85]), ("no grades", []),
])
def test_gpa_formats(record, text, expected):
    found = _numbers("gpa", record(), [Page(1, text, "text")], TODAY)
    assert [round(value, 3) for value, *_ in found] == expected


def test_a_degree_that_is_not_finished_is_not_a_graduation(index, llm):
    answer, _ = run(index, llm, ask(("graduation_year", "more_than", 2018), kind="list"))
    assert answer.startswith("1 of 3") and "Ann Lee (2019)" in answer and "Bob" not in answer


@pytest.mark.parametrize("text, expected", [
    ("Jun 2020", (2020, 6)), ("03/2022", (2022, 3)), ("2018.04", (2018, 4)), ("05.2020", (2020, 5)),
    ("Sept 2021", (2021, 9)), ("2016", (2016, 1)), ("today", (2026, 12)), ("soon", None), (None, None),
])
def test_dates(text, expected):
    assert _month(text, TODAY) == (expected and expected[0] * 12 + expected[1] - 1)


def test_overlapping_jobs_count_once(record):
    jobs = [job("A", "01/2020", "01/2022"), job("B", "01/2021", "01/2023"), job("C", "01/2024", "01/2025"), job("D", None, "2030")]
    assert _numbers("years_of_experience", record(experience=jobs), [], TODAY)[0][0] == 4


@pytest.mark.parametrize("name, level", [
    ("MBA", 2), ("M.Sc. Statistics", 2), ("BS Accountancy", 1), ("B.Com Business", 1), ("Bachelor of Arts", 1),
    ("PhD", 3), ("Diploma in Culinary Arts", None),
])
def test_degree_levels(record, name, level):
    found = _numbers("degree_level", record(education=[degree(name, "2019")]), [], TODAY)
    assert [value for value, *_ in found] == ([level] if level else [])


def test_words_are_matched_whole():
    assert _mention("Java", "JavaScript") is None and _mention("C", "C++ and C#") is None
    assert _mention("go", "Ready to go") is None and _mention("go", "Ready to go\nGo, Rust") == "Go, Rust"
    assert _mention("software developer", "x\nJunior Soft ware Developer, Acme\ny") == "Junior Soft ware Developer, Acme"


def test_every_condition_must_hold(index, llm):
    answer, _ = run(index, llm, ask(("skill", "Go"), ("years_of_experience", "at_least", 5)))
    assert answer.startswith("1 of 3") and "Ann Lee" in answer and "Bob" not in answer


def test_total(index, llm):
    assert run(index, llm, ask(kind="total"))[0] == "There are 3 resumes."


@pytest.mark.parametrize("reply", [
    ask(kind="other"), ask(kind="count"),  # no condition understood: never answer "all of them"
    ask(("gpa", "more_than", 3), ("unsupported", "Berlin")),
    ask(("skill", "COBOL")), ask(("gpa", "more_than", 3.7)),
])
def test_search_answers_what_filters_cannot(index, llm, reply):
    assert run(index, llm, reply, "How many have 3 or more?") is None


def test_no_certifications_is_a_number_too(index, llm):
    index.records["ann"]["certifications"] = [{"name": "Go", "issuer": None, "date": None}]
    assert run(index, llm, ask(("certification_count", "exactly", 0)))[0].startswith("2 of 3")
    assert run(index, llm, ask(("certification_count", "stated", 0)))[0].startswith("1 of 3")


def test_the_scale_in_the_question_counts(index, llm):
    assert run(index, llm, ask(("gpa", "more_than", 4.5)), "How many have a GPA above 4.5 out of 5?")[0].startswith("1 of 3")


@pytest.mark.parametrize("question", ["Who knows Go?", "How many years has Ann Lee worked?",
                                      "How many know Go or C?", "How many don't know Go?", "How many do not know Go?"])
def test_other_questions_cost_no_extra_model_call(index, llm, question):
    assert filter_answer(question, index, llm) is None
    assert llm.prompts == []


def test_answer_has_checked_citations(index, llm):
    llm.replies = [ask(("years_of_experience", "more_than", 8))]
    result = answer_question("1", "Who has more than 8 years of experience?", index, llm)
    assert result["answerable"] and "Ann Lee" in result["answer"]
    assert result["citations"] == [{"resume_id": "ann", "page": 1, "quote": "Welder, Acme, 2016 - Present"}]


def test_since_a_year_includes_it(index, llm):
    reply = ask(("graduation_year", "more_than", 2019))
    assert run(index, llm, reply, "How many graduated since 2019?")[0].startswith("1 of 3")
    assert run(index, llm, reply, "How many graduated after 2019?")[0].startswith("None of the 3")


def test_a_job_torn_apart_by_columns_still_gets_a_quote(index, llm):
    index.pages["ann"] = [Page(1, "2016 - Present\nAnn Lee\nSkills\nCooking\nMusic\nWelder", "text")]
    llm.replies = [ask(("current_job", "welder"))]
    result = answer_question("1", "How many welders are there?", index, llm)
    assert "Ann Lee (Welder, Acme" in result["answer"]
    assert [c["quote"] for c in result["citations"]] == ["Welder"]


def test_words_that_exist_but_never_with_the_number_give_none(index, llm):
    reply = ask(("skill", "Go"), ("years_of_experience", "less_than", 5))
    assert run(index, llm, reply)[0].startswith("None of the 3")  # never left to the model's arithmetic
