"""Scans and pictures: the vision model reads, OCR checks its numbers."""

import io

import fitz
import pytest
from PIL import Image

import src.answer as answer
import src.load as load
from src.index import Index, chunk_pages
from src.llm import LLMError
from src.load import Box, Page, load_document, number_doubts, on_rows


@pytest.mark.parametrize("vlm, ocr, unsure, unread", [
    ("Jun 2025 – Sep 2025, GPA 3.58/4.0", "Jun 2025-Sep 2025, GPA 3.58 / 4.0", [], []),
    ("+84 91 000 0211", "+8491000 0211", [], []),
    ("worked in 2023 and 2023", "worked in 2025 and 2025", ["2023"], ["2025"]),
    ("Acme, 2020 to 2021", "Acme, 2020 to 2020", ["2021"], ["2020"]),
    ("Advised 60 firms", "Advised 6o firms", ["60"], []),
    ("Acme\nBolt", "Acme 2019 - 2020\nBolt", [], ["2019", "2020"]),
    ("3 people", "8 people", [], []),  # single digits are too often a misread bullet or letter
])
def test_number_doubts(vlm, ocr, unsure, unread):
    assert (number_doubts(vlm, ocr), number_doubts(ocr, vlm)) == (unsure, unread)


@pytest.fixture
def ocr(monkeypatch):
    """OCR that sees the given lines in every image."""
    def see(*lines):
        monkeypatch.setattr(load, "ocr_boxes", lambda image: [Box(0, 20 * i, 200, 20 * i + 10, x) for i, x in enumerate(lines)])
    return see


@pytest.fixture
def scan(tmp_path):
    Image.new("RGB", (300, 200), "white").save(tmp_path / "scan.png")
    return tmp_path / "scan.png"


def test_the_vision_model_reads_and_ocr_checks(ocr, scan, tmp_path):
    ocr("Phm Nhu", "Audit Intern 2025")
    pages = load_document(scan, tmp_path / "s", lambda image: "Phạm Như\nAudit Intern 2023")
    assert pages == [Page(1, "Phạm Như\nAudit Intern 2023", "vlm", ("2023",), ("2025",))]
    assert load_document(scan, tmp_path / "s", lambda image: pytest.fail("not cached")) == pages


def test_without_a_vision_model_ocr_reads(ocr, scan, tmp_path):
    ocr("Phm Nhu", "Audit Intern 2025")
    assert load_document(scan, tmp_path / "s") == [Page(1, "Phm Nhu\nAudit Intern 2025", "ocr")]


def test_a_file_read_by_ocr_is_read_again_once_a_vision_model_is_there(ocr, scan, tmp_path):
    ocr("Phm Nhu works here")
    load_document(scan, tmp_path / "s")
    assert load_document(scan, tmp_path / "s", lambda image: "Phạm Như works here")[0].method == "vlm"


@pytest.mark.parametrize("reply", ["", "Ann", LLMError("no room")])
def test_ocr_takes_over_when_the_vision_model_fails_or_leaves_most_out(ocr, scan, tmp_path, reply):
    def read(image):
        if isinstance(reply, Exception):
            raise reply
        return reply
    ocr("Ann Lee", "Welder at Acme since 2019")
    assert load_document(scan, tmp_path / "s", read) == [Page(1, "Ann Lee\nWelder at Acme since 2019", "ocr")]


def test_the_vision_model_reads_a_page_in_which_ocr_finds_nothing(ocr, scan, tmp_path):
    ocr()
    assert load_document(scan, tmp_path / "s", lambda image: "Interests\nRunning since 2019") == [
        Page(1, "Interests\nRunning since 2019", "vlm", ("2019",), ())]


def test_ocr_reads_the_halves_of_a_page_in_which_it_finds_nothing(monkeypatch, scan, tmp_path):
    """It overlooks a single short line on an otherwise empty page."""
    monkeypatch.setattr(load, "ocr_boxes", lambda image: [] if image.height == 200 else [Box(0, 20, 90, 30, "Interests")])
    assert load_document(scan, tmp_path / "s")[0].text.split() == ["Interests", "Interests"]


def _row(y, *cells):
    return [Box(x, y, x + 9 * len(text), y + 12, text) for x, text in cells]


JOBS = [
    *_row(0, (0, "Experience")),
    *_row(20, (0, "Calder Finch"), (700, "New York, NY")), *_row(40, (0, "Associate"), (700, "Jul 2024- Present")),
    *_row(60, (0, "Leads mergers in the healthcare")), *_row(80, (0, "sector.")),
    *_row(100, (0, "Calder Finch"), (700, "New York, NY")), *_row(120, (0, "Analyst"), (700, "Jul 2021- Jun 2024")),
    *_row(140, (0, "Built 14 m0dels.")),
]


def test_dates_the_vision_model_moved_go_back_to_their_row():
    moved = """Experience

Calder Finch
Associate
• Leads mergers in the healthcare sector.
New York, NY
Jul 2024 – Present
Calder Finch
Analyst
• Built 14 models.
New York, NY
Jul 2021 – Jun 2024"""
    assert on_rows(moved, JOBS, 1000).splitlines() == [
        "Experience", "Calder Finch New York, NY", "Associate Jul 2024 – Present", "• Leads mergers in the healthcare sector.",
        "Calder Finch New York, NY", "Analyst Jul 2021 – Jun 2024", "• Built 14 models."]


def test_two_lines_that_ocr_joined_stay_in_order():
    boxes = [*_row(0, (0, "Audit SeniorOct 2021-Present")), *_row(20, (0, "Leads audits."))]
    assert on_rows("Audit Senior\nLeads audits.\nOct 2021 – Present", boxes, 1000) == "Audit Senior Oct 2021 – Present\nLeads audits."


def test_a_line_ocr_did_not_see_stays_behind_the_line_before_it():
    boxes = [*_row(0, (0, "Experience")), *_row(40, (0, "Welder at Acme Shipyard")), *_row(80, (0, "Education and training"))]
    text = "Experience\nWelder at Acme Shipyard\nHà Nội\nEducation and training"
    assert on_rows(text, boxes, 1000) == text


@pytest.mark.parametrize("boxes", [[], _row(0, (0, "x7#q"), (300, "zzkk pp"))])
def test_the_model_keeps_its_order_when_ocr_saw_something_else(boxes):
    assert on_rows("Second line\nFirst line", boxes, 1000) == "Second line\nFirst line"


def _pdf(tmp_path, *rects):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for i in range(6):
        page.insert_text((50, 100 + i * 15), "Welder at Acme, repairs ships and bridges", fontsize=10)
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(buffer, "PNG")
    for rect in rects:
        page.insert_image(fitz.Rect(rect), stream=buffer.getvalue())
    doc.save(tmp_path / "cv.pdf")
    return tmp_path / "cv.pdf"


def test_text_in_a_picture_is_added_to_a_text_page(ocr, tmp_path):
    ocr("Certified Welder 2024")
    path = _pdf(tmp_path, (50, 400, 250, 500))
    page, = load_document(path, tmp_path / "s", lambda image: "Certified Welder 2021")
    assert page.text.endswith("bridges\n\nPicture:\nCertified Welder 2021") and page.method == "text"
    assert (page.unsure, page.unread) == (("2021",), ("2024",))


@pytest.mark.parametrize("rect, seen", [
    ((50, 400, 70, 420), "Certified Welder"),  # an icon
    ((40, 80, 400, 200), "Certified Welder"),  # a background: the page's own text lies on it
    ((50, 400, 250, 500), "r"),  # a photo in which OCR sees a stray letter
])
def test_icons_backgrounds_and_photos_add_nothing(ocr, tmp_path, rect, seen):
    ocr(seen)
    page, = load_document(_pdf(tmp_path, rect), tmp_path / "s", lambda image: pytest.fail("no need to read this"))
    assert "Picture" not in page.text


def test_picture_text_is_a_piece_and_does_not_change_the_section_of_the_next_page():
    pages = [Page(1, "Experience\nWelder, Acme\n\nPicture:\nCertified Welder", "text"), Page(2, "Cook, Bistro 2015 - 2019", "text")]
    assert [(c.section, c.text) for c in chunk_pages("x", pages)] == [
        ("experience", "Experience\nWelder, Acme"), ("picture", "Picture:\nCertified Welder"),
        ("experience", "Cook, Bistro 2015 - 2019")]


def _index(page):
    return Index(records={"ann": {"name": "Ann Lee"}}, pages={"ann": [page]}, chunks=[], vectors=None)


def test_an_answer_that_rests_on_an_unsure_number_says_so():
    index = _index(Page(1, "Intern 2023, Clerk 2019", "vlm", ("2023",), ("2025",)))
    cite = lambda quote: {"id": 1, "answer": "Ann Lee.", "answerable": True, "citations": [{"resume_id": "ann", "page": 1, "quote": quote}]}  # noqa: E731
    noted = answer.with_doubts(cite("Intern 2023"), "When did Ann Lee start?", index)["answer"]
    assert noted == "Ann Lee.\nCheck the original: ann, page 1 is an image, and 2023 may be misread (a second reader saw 2025)."
    assert answer.with_doubts(cite("Clerk 2019"), "When did Ann Lee start?", index)["answer"] == "Ann Lee."


def test_a_refusal_says_when_numbers_of_that_candidate_were_not_read():
    index = _index(Page(1, "Intern", "vlm", (), ("2025",)))
    refusal = {"id": 1, "answer": answer.REFUSAL, "answerable": False, "citations": []}
    noted = answer.with_doubts(refusal, "When did Ann Lee start?", index)
    assert noted["answer"].startswith(answer.REFUSAL + "\nCheck the original: ann, page 1") and not noted["answerable"]
    assert answer.with_doubts(refusal, "Who has a law degree?", index) == refusal


@pytest.mark.parametrize("printed, said", [("2023", "from June 2023 on"), ("03/2021", "since March 2021"), ("3.58/4.0", "a GPA of 3.58/4.0")])
def test_an_unsure_number_in_the_answer_counts_even_if_the_quote_leaves_it_out(printed, said):
    index = _index(Page(1, f"Intern {printed}", "vlm", (printed,)))
    result = {"id": 1, "answer": f"Ann Lee, {said}.", "answerable": True, "citations": [{"resume_id": "ann", "page": 1, "quote": "Intern"}]}
    assert "may be misread" in answer.with_doubts(result, "", index)["answer"]
