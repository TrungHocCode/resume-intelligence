import json

import pytest

from src.answer import REFUSAL, answer_question, ask_file, find_quote
from src.index import Index, chunk_pages
from src.llm import LLMError
from src.load import Page


@pytest.fixture
def make_index(llm, record):
    def make(people):
        """people: {resume_id: (name, [page texts])}"""
        pages = {rid: [Page(i, t, "text") for i, t in enumerate(texts, 1)]
                 for rid, (_, texts) in people.items()}
        chunks = [c for rid in people for c in chunk_pages(rid, pages[rid])]
        return Index(records={rid: record(name=name) for rid, (name, _) in people.items()},
                     pages=pages, chunks=chunks, vectors=llm.embed([c.text for c in chunks]))
    return make


@pytest.fixture
def index(make_index):
    return make_index({
        "maya": ("Maya Lindqvist", ["Senior Python Developer at Acme", "Phone 555 010 2233"]),
        "omar": ("Omar Haddad", ["What is the phone phone phone number of Omar"]),
    })


def reply(answer="yes", answerable=True, *quotes):
    return {"citations": [{"resume_id": r, "quote": q} for r, q in quotes],
            "answerable": answerable, "answer": answer}


def pages(*texts):
    return [Page(i, text, "text") for i, text in enumerate(texts, 1)]


def test_quote_found_despite_ocr_noise():
    found = find_quote("Senior Python Developer", pages("x", "Role: Senior Pyth0n Developer, Acme"))
    assert found == (2, "Senior Pyth0n Developer")


def test_quote_found_across_lines_and_case():
    assert find_quote("acme corp, Oslo", pages("At Acme\nCorp,  Oslo")) == (1, "Acme Corp, Oslo")


def test_short_quote_needs_exact_match():
    assert find_quote("Java", pages("JavaScript")) is None
    assert find_quote("C", pages("C++ and C#")) is None
    assert find_quote("C++", pages("Python, C++, SQL")) == (1, "C++")
    assert find_quote(" ", pages("text")) is None


def test_invented_quote_is_dropped(index, llm):
    llm.replies = [reply("He won a prize", True, ("maya", "Winner of the national chess prize"))]
    result = answer_question("1", "Did Maya win a prize?", index, llm)
    assert result == {"id": "1", "answer": REFUSAL, "citations": [], "answerable": False}


def test_page_number_comes_from_code(index, llm):
    llm.replies = [reply("555 010 2233", True, ("maya", "Phone 555 010 2233"), ("maya", "Phone 555 010 2233"))]
    result = answer_question("1", "What is Maya's phone?", index, llm)
    assert result["citations"] == [{"resume_id": "maya", "page": 2, "quote": "Phone 555 010 2233"}]
    assert result["answerable"] is True


def test_quote_from_another_resume_is_dropped(index, llm):
    llm.replies = [reply("yes", True, ("omar", "Senior Python Developer at Acme"))]
    assert answer_question("1", "Who knows Python?", index, llm)["citations"] == []


def test_unknown_candidate_is_refused(index, llm):
    llm.replies = [reply("Not found", False, ("maya", "Phone 555 010 2233"))]
    result = answer_question("1", "What is Zelda Quist's phone?", index, llm)
    assert result["citations"] == [] and result["answerable"] is False


def test_named_candidate_limits_search(index, llm):
    question = "What is Maya's phone number?"
    assert index.rank(question, llm)[0].resume_id == "omar"
    assert {c.resume_id for c in index.search(question, 5, llm)} == {"maya"}


def test_same_name_searches_every_match(make_index, llm):
    index = make_index({
        "maya_1": ("Maya Lindqvist", ["Data engineer in Oslo"]),
        "maya_2": ("MAYA LINDQVIST", ["Nurse in Bergen"]),
        "chen": ("Maya Chen", ["Lawyer"]),
    })
    assert index.named_in("Where does Maya Lindqvist live?") == ["maya_1", "maya_2"]
    assert index.named_in("Where does Maya live?") == ["maya_1", "maya_2", "chen"]
    llm.replies = [reply("Oslo and Bergen", True, ("maya_1", "Data engineer in Oslo"), ("maya_2", "Nurse in Bergen"))]
    result = answer_question("1", "Where does Maya Lindqvist live?", index, llm)
    assert "[maya_1, page 1]" in llm.prompts[0] and "[maya_2, page 1]" in llm.prompts[0]
    assert [c["resume_id"] for c in result["citations"]] == ["maya_1", "maya_2"]
    assert "maya_1, maya_2 are different people" in llm.prompts[0]


def test_different_names_get_no_same_name_note(index, llm):
    llm.replies = [reply()]
    answer_question("1", "Compare Maya and Omar", index, llm)
    assert "different people" not in llm.prompts[0]


def test_comparison_gets_chunks_for_everyone_named(make_index, llm):
    index = make_index({
        "a": ("Ana Ruiz", ["backend experience " * 90, "backend experience " * 90, "backend experience"]),
        "b": ("Ben Cole", ["gardening"]),
    })
    found = index.search("Who has more backend experience, Ana or Ben?", 5, llm)
    assert {c.resume_id for c in found} == {"a", "b"}


def test_common_word_is_not_a_name(make_index):
    index = make_index({"will": ("Will Page", ["x"])})
    assert index.named_in("Who will need a second page?") == []
    assert index.named_in("Will anyone relocate?") == []
    assert index.named_in("Does Will know Go?") == ["will"]
    assert index.named_in("will page experience") == ["will"]


def test_names_match_without_accents_and_with_possessive(make_index):
    index = make_index({"jose": ("José Núñez-Ortiz", ["x"]), "none": (None, ["y"])})
    for question in ("jose nunez-ortiz email", "José's email", "email of Nunez"):
        assert index.named_in(question) == ["jose"]


def test_many_profiles_fit_context(make_index, llm, record):
    index = make_index({f"p{i:03}": (f"Person{i} Surname{i}", [f"filler text {i}"]) for i in range(200)})
    index.pages["p150"][0] = Page(1, "expert in zymurgy", "text")
    index.chunks[150] = chunk_pages("p150", index.pages["p150"])[0]
    index.vectors[150] = llm.embed(["expert in zymurgy"])[0]
    for rid in index.records:
        index.records[rid]["skills"] = [f"skill{i}" for i in range(60)]
    llm.replies = [reply("p150", True, ("p150", "expert in zymurgy"))]
    assert answer_question("1", "Who is an expert in zymurgy?", index, llm)["answerable"]
    assert llm.count_tokens(llm.prompts[0]) < llm.ctx_size
    assert "[p150] Person150 Surname150" in llm.prompts[0]


def test_job_description_only_when_asked(index, llm):
    llm.replies = [reply(), reply()]
    answer_question("1", "Who fits this job best?", index, llm, "WE NEED A BAKER")
    answer_question("2", "Who knows Python?", index, llm, "WE NEED A BAKER")
    assert "WE NEED A BAKER" in llm.prompts[0]
    assert "WE NEED A BAKER" not in llm.prompts[1]


def run_file(tmp_path, index, llm, lines):
    questions, output = tmp_path / "q.jsonl", tmp_path / "deep" / "a.jsonl"
    questions.write_text("\n".join(lines), encoding="utf-8-sig")
    failed = ask_file(questions, output, index, llm)
    return failed, [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


def test_missing_id_uses_line_number(tmp_path, index, llm):
    llm.replies = [reply(), reply(), reply()]
    _, answers = run_file(tmp_path, index, llm, [
        '{"id": "a", "question": "x"}', '{"id": 7, "question": "y"}', '{"question": "z"}'])
    assert [a["id"] for a in answers] == ["a", 7, "3"]


def test_one_failed_question_still_writes_a_line(tmp_path, index, llm):
    llm.replies = [LLMError("boom"), reply("ok", True, ("maya", "Senior Python Developer"))]
    failed, answers = run_file(tmp_path, index, llm, [
        '{"id": "1", "question": "x"}', "not json", '{"id": "3"}', "", '{"id": "5", "question": "y"}'])
    assert failed == 3
    assert [(a["id"], a["answerable"]) for a in answers] == [
        ("1", False), ("2", False), ("3", False), ("5", True)]


@pytest.fixture
def hana(make_index, record):
    index = make_index({"hana": ("Hana Kobayashi", [
        "Hana Kobayashi\nhana.k@example.com\nEXPERIENCE\nCloudHarbor, Site Reliability Engineer, 03/2019 - Present\n"
        "Runs clusters.\nSKILLS\nLanguages: Go, Python\nTools: Kubernetes, Docker"])})
    index.records["hana"] = record(
        name="Hana Kobayashi", email="hana.k@example.com", skills=["Go", "Python", "Kubernetes", "Docker"],
        experience=[{"company": "CloudHarbor", "title": "Site Reliability Engineer", "start": "03/2019",
                     "end": "Present", "description": None}],
        certifications=[{"name": "Invented Diploma of Magic", "issuer": None, "date": None}])
    return index


@pytest.mark.parametrize("quote, expected", [
    ("Site Reliability Engineer, CloudHarbor, 03/2019, Present",
     ["CloudHarbor, Site Reliability Engineer, 03/2019 - Present"]),
    ("Hana Kobayashi | email: hana.k@example.com", ["Hana Kobayashi", "hana.k@example.com"]),
    ("skills: Go, Python, Kubernetes, Docker", ["Languages: Go, Python Tools: Kubernetes, Docker"]),
])
def test_profile_quote_is_traced_to_the_resume_line(hana, llm, quote, expected):
    llm.replies = [reply("yes", True, ("hana", quote))]
    result = answer_question("1", "x", hana, llm)
    assert [c["quote"] for c in result["citations"]] == expected


@pytest.mark.parametrize("quote", [
    "Invented Diploma of Magic",  # in the profile by an extraction mistake, not in the resume
    "Site Reliability Engineer, Google, 03/2019, Present; Chief Scientist, NASA, 2001",
])
def test_quote_missing_from_profile_or_resume_is_dropped(hana, llm, quote):
    llm.replies = [reply("yes", True, ("hana", quote))]
    assert answer_question("1", "x", hana, llm)["answerable"] is False


@pytest.fixture
def long_index(make_index):
    """Two long resumes; the last page never ranks in the top chunks for "Spark"."""
    def person(name, fact, words):
        return name, ["Spark pipelines " * (words // 2), "Spark again", fact]

    def make(words):
        return make_index({
            "maya": person("Maya Lindqvist", "Hobby: zymurgy", words),
            "omar": person("Omar Haddad", "Hobby: falconry", words),
            "hana": person("Hana Kobayashi", "Hobby: origami", words),
        })
    return make


def ask_one(question, index, llm):
    llm.replies = [reply()]
    answer_question("1", question, index, llm)
    return llm.prompts[-1]


def test_named_candidate_sends_whole_resume(long_index, llm):
    index = long_index(1000)
    question = "Does Maya use Spark?"
    assert not any("zymurgy" in c.text for c in index.search(question, 5, llm))
    prompt = ask_one(question, index, llm)
    assert "[maya, page 3]\nHobby: zymurgy" in prompt
    assert "falconry" not in prompt and "[omar] Omar Haddad" in prompt


def test_two_named_candidates_send_both_resumes(long_index, llm):
    prompt = ask_one("Who uses Spark more, Maya or Omar?", long_index(1000), llm)
    assert "[maya, page 3]\nHobby: zymurgy" in prompt
    assert "[omar, page 3]\nHobby: falconry" in prompt
    assert "origami" not in prompt


def test_named_resumes_too_long_use_chunks(long_index, llm):
    prompt = ask_one("Who uses Spark more, Maya or Omar?", long_index(3000), llm)
    assert "zymurgy" not in prompt
    assert "[maya, page 1]" in prompt and "[omar, page 1]" in prompt
    assert "[hana] Hana Kobayashi" in prompt
    assert llm.count_tokens(prompt) < llm.ctx_size


def test_no_name_still_uses_chunks(long_index, llm):
    index = long_index(1000)
    prompt = ask_one("Who uses Spark?", index, llm)
    assert prompt.count(", page ") == 5
    assert "zymurgy" not in prompt


def test_fuzzy_quote_never_cuts_a_word():
    page = pages("dashboard built with React\nCERTIFICATIONS\nCertified Kubernetes Administrator, 2023")
    _, quote = find_quote("xct CERTIFICATIONS Certified Kubernetes Administratr", page)
    assert quote == "React CERTIFICATIONS Certified Kubernetes Administrator"
