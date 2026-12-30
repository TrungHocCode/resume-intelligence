import json
import subprocess
import sys

import jsonschema
import pytest
from PIL import Image, ImageDraw, ImageFont

import src.extract as extract
from src.extract import SCHEMA, extract_dir, extract_resume, merge_records
from src.llm import LLMError
from src.load import Page

EMPTY = {"name": None, "email": None, "phone": None, "education": [], "experience": [],
         "skills": [], "projects": [], "certifications": []}


class FakeLLM:
    chat_model = "fake"
    ctx_size = 8192
    read_image = None

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def chat_json(self, system, user, schema, max_tokens):
        self.prompts.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {**EMPTY, **reply}

    def count_tokens(self, text):
        return len(text.split())


@pytest.fixture
def resume(monkeypatch, tmp_path):
    """Makes a resume file whose pages have the given texts."""

    def make(*texts):
        monkeypatch.setattr(extract, "load_document", lambda path, store, read_image: [
            Page(i, text, "text") for i, text in enumerate(texts, 1)])
        path = tmp_path / "maya.pdf"
        path.write_bytes(b"content")
        return path

    return make


def test_output_matches_schema(resume, tmp_path):
    job = {"company": "Acme", "title": "Engineer", "start": "2021", "end": "Present",
           "description": None}
    llm = FakeLLM({"name": "Maya", "experience": [job]})
    record = extract_resume(resume("Maya Engineer Acme 2021 Present"), llm, tmp_path / "store")
    jsonschema.validate(record, SCHEMA)
    assert record["experience"] == [job]
    assert record["source"]["file"] == "maya.pdf"


def test_invented_email_and_phone_become_null(resume, tmp_path):
    llm = FakeLLM({"email": "maya@invented.com", "phone": "+1 555 999 0000"})
    record = extract_resume(resume("Maya maya@example.com 555 010 2233"), llm, tmp_path / "store")
    assert (record["email"], record["phone"]) == (None, None)


def test_phone_matches_on_digits(resume, tmp_path):
    llm = FakeLLM({"email": "Maya@Example.com", "phone": "(090) 123-4567"})
    record = extract_resume(resume("maya@example.com 090 123 4567"), llm, tmp_path / "store")
    assert (record["email"], record["phone"]) == ("Maya@Example.com", "(090) 123-4567")


def test_blank_values_become_null_or_disappear(resume, tmp_path):
    school = {"institution": "Northfield", "degree": " ", "field": "N/A", "start": "", "end": "2020"}
    blank = dict.fromkeys(school)
    llm = FakeLLM({"name": "", "skills": ["Python", " ", "python"], "education": [school, blank]})
    record = extract_resume(resume("x"), llm, tmp_path / "store")
    assert record["name"] is None
    assert record["skills"] == ["Python"]
    assert record["education"] == [
        {"institution": "Northfield", "degree": None, "field": None, "start": None, "end": "2020"}]


def test_long_resume_is_split_by_page(resume, tmp_path):
    llm = FakeLLM({"name": "Maya", "skills": ["Python", "SQL"]}, {"skills": ["sql", "Go"]})
    llm.ctx_size = extract.OUTPUT_TOKENS + extract.PROMPT_TOKENS + 100
    record = extract_resume(resume("first " * 80, "second " * 80), llm, tmp_path / "store")
    assert len(llm.prompts) == 2
    assert "second" not in llm.prompts[0]
    assert (record["name"], record["skills"]) == ("Maya", ["Python", "SQL", "Go"])


def test_oversized_page_is_split_too(resume, tmp_path):
    llm = FakeLLM({"skills": ["A"]}, {"skills": ["B"]})
    llm.ctx_size = extract.OUTPUT_TOKENS + extract.PROMPT_TOKENS + 100
    record = extract_resume(resume("\n".join(["word"] * 160)), llm, tmp_path / "store")
    assert record["skills"] == ["A", "B"]


def test_failed_whole_resume_is_retried_by_page(resume, tmp_path):
    llm = FakeLLM(LLMError("cut off"), {"name": "Maya"}, {"skills": ["Go"]})
    record = extract_resume(resume("one", "two"), llm, tmp_path / "store")
    assert (record["name"], record["skills"]) == ("Maya", ["Go"])


def test_merge_keeps_first_value():
    merged = merge_records([{**EMPTY, "name": "Maya"}, {**EMPTY, "name": "Other", "phone": "1"}])
    assert (merged["name"], merged["phone"]) == ("Maya", "1")


def test_result_is_cached_per_model(resume, tmp_path):
    path, store = resume("text"), tmp_path / "store"
    llm = FakeLLM({"name": "First"}, {"name": "Second"})
    assert extract_resume(path, llm, store)["name"] == "First"
    assert extract_resume(path, llm, store)["name"] == "First"
    llm.chat_model = "other"
    assert extract_resume(path, llm, store)["name"] == "Second"


def test_bad_file_does_not_stop_run(tmp_path, capsys):
    folder, output = tmp_path / "in", tmp_path / "out"
    folder.mkdir()
    (folder / "bad.pdf").write_bytes(b"not a pdf")
    image = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(image).text((40, 60), "Maya Lindqvist", "black", ImageFont.load_default(60))
    image.save(folder / "good.png")
    assert extract_dir(folder, output, FakeLLM({"name": "Maya"}), tmp_path / "store") == 1
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in output.iterdir()}
    for record in records.values():
        jsonschema.validate(record, SCHEMA)
    assert records["bad"]["name"] is None and records["good"]["name"] == "Maya"
    assert "bad.pdf" in capsys.readouterr().err


def test_missing_input_folder_exits_with_message(tmp_path):
    result = subprocess.run(
        [sys.executable, "run.py", "extract", "--input", str(tmp_path / "nope"),
         "--output", str(tmp_path / "out")], capture_output=True, text=True)
    assert result.returncode != 0
    assert "nope" in result.stderr and "Traceback" not in result.stderr
