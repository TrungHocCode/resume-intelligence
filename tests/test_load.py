import hashlib

import fitz
import pytest
from PIL import Image, ImageDraw, ImageFont

import src.load as load
from src.load import Box, LoadError, Page, file_sha256, list_resumes, load_document, order_boxes


def _text_png(path, text, size=(1200, 260), font_size=48):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=font_size)
    draw.text((40, (size[1] - font_size) // 2), text, fill="black", font=font)
    image.save(path)
    return path


def _image_pdf_page(doc, text, dpi=150):
    source = fitz.open()
    source_page = source.new_page(width=595, height=200)
    source_page.insert_text((40, 120), text, fontsize=36)
    png = source_page.get_pixmap(dpi=dpi).tobytes("png")
    source.close()

    page = doc.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=png)
    return page


def test_two_columns_read_left_then_right(tmp_path):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    header = "JORDAN TAYLOR CURRICULUM VITAE RESUME"
    left = [
        "Left Column Entry Number One",
        "Left Column Entry Number Two",
        "Left Column Entry Number Three",
    ]
    right = [
        "Right Column Entry Number One",
        "Right Column Entry Number Two",
        "Right Column Entry Number Three",
    ]
    page.insert_text((50, 60), header, fontsize=20)
    for i, line in enumerate(left):
        page.insert_text((50, 140 + i * 24), line, fontsize=12)
    for i, line in enumerate(right):
        page.insert_text((340, 140 + i * 24), line, fontsize=12)
    path = tmp_path / "columns.pdf"
    doc.save(path)
    doc.close()

    pages = load_document(path, tmp_path / "store")
    assert len(pages) == 1
    assert pages[0].method == "text"
    assert pages[0].text.splitlines() == [header, *left, *right]


def test_right_aligned_dates_stay_on_their_row(tmp_path):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 100), "Acme Corporation International", fontsize=12)
    page.insert_text((480, 100), "2020", fontsize=12)
    page.insert_text((50, 125), "Beta Industries Worldwide", fontsize=12)
    page.insert_text((480, 125), "2022", fontsize=12)
    path = tmp_path / "dates.pdf"
    doc.save(path)
    doc.close()

    pages = load_document(path, tmp_path / "store")
    assert pages[0].method == "text"
    tokens = [t for t in pages[0].text.split() if t in {"Acme", "2020", "Beta", "2022"}]
    assert tokens == ["Acme", "2020", "Beta", "2022"]

    boxes = [
        Box(50, 91, 100, 102, "Acme"),
        Box(480, 91, 520, 102, "2020"),
        Box(50, 111, 100, 122, "Beta"),
        Box(480, 111, 520, 122, "2022"),
    ]
    assert [b.text for b in order_boxes(boxes, 595)] == ["Acme", "2020", "Beta", "2022"]


def test_mixed_pdf_routes_per_page(tmp_path):
    doc = fitz.open()
    page1 = doc.new_page(width=595, height=842)
    page1.insert_text(
        (50, 100),
        "Text Layer Page Marker with enough visible characters to use the text route.",
        fontsize=14,
    )
    _image_pdf_page(doc, "Scanned Page Marker")
    path = tmp_path / "mixed.pdf"
    doc.save(path)
    doc.close()

    pages = load_document(path, tmp_path / "store")
    assert [p.number for p in pages] == [1, 2]
    assert [p.method for p in pages] == ["text", "ocr"]
    assert "Text Layer Page Marker" in pages[0].text
    assert "scanned" in pages[1].text.lower()
    assert "marker" in pages[1].text.lower()


def test_hidden_text_is_ignored(tmp_path):
    doc = fitz.open()
    page = _image_pdf_page(doc, "VISIBLE PHOTO RESUME", dpi=200)
    hidden = "CONFIDENTIAL HIDDEN SECRET TEXT THAT MUST NOT COUNT OR APPEAR " * 3
    page.insert_text((30, 30), hidden, fontsize=9, render_mode=3)
    path = tmp_path / "hidden.pdf"
    doc.save(path)
    doc.close()

    pages = load_document(path, tmp_path / "store")
    assert len(pages) == 1
    assert pages[0].method == "ocr"
    lowered = pages[0].text.lower()
    assert any(word in lowered for word in ("visible", "photo", "resume"))
    for word in ("confidential", "hidden", "secret"):
        assert word not in lowered


def test_image_is_page_one(tmp_path):
    path = _text_png(tmp_path / "photo.png", "Jordan Taylor Python Developer")
    pages = load_document(path, tmp_path / "store")
    assert len(pages) == 1
    assert pages[0].number == 1
    assert pages[0].method == "ocr"
    assert "python" in pages[0].text.lower()


def _zero_page_pdf_bytes():
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [] /Count 0 >>",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(data)
    data += b"xref\n0 3\n0000000000 65535 f \n"
    for offset in offsets:
        data += f"{offset:010d} 00000 n \n".encode()
    data += b"trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n"
    data += str(xref).encode() + b"\n%%EOF\n"
    return bytes(data)


def test_corrupt_and_locked_files_raise(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Encrypted resume text")
    locked = tmp_path / "locked.pdf"
    doc.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="secret")
    doc.close()

    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")

    garbage = tmp_path / "garbage.pdf"
    garbage.write_bytes(b"\x00\x01not a pdf or image\xff" * 20)

    zero = tmp_path / "zero.pdf"
    zero.write_bytes(_zero_page_pdf_bytes())

    bad_image = tmp_path / "bad.png"
    bad_image.write_bytes(b"this is not a png file")

    store = tmp_path / "store"
    for path in (empty, garbage, locked, zero, bad_image):
        with pytest.raises(LoadError) as caught:
            load_document(path, store)
        assert path.name in str(caught.value)


def test_list_resumes(tmp_path):
    (tmp_path / "Anna B.PDF").write_bytes(b"x")
    (tmp_path / "x.pdf").write_bytes(b"x")
    (tmp_path / "x.jpg").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("ignore me")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "inside.pdf").write_bytes(b"x")

    result = list_resumes(tmp_path)
    assert list(result) == ["Anna B", "x_jpg", "x_pdf"]
    assert result["Anna B"] == tmp_path / "Anna B.PDF"
    assert result["x_jpg"] == tmp_path / "x.jpg"
    assert result["x_pdf"] == tmp_path / "x.pdf"


def test_second_load_uses_cache(tmp_path, monkeypatch):
    path = _text_png(tmp_path / "cached.png", "Cache Test")
    calls = []

    def fake_ocr(image):
        calls.append(image)
        return [Box(10, 10, 300, 40, "Cached Resume Text")]

    monkeypatch.setattr(load, "ocr_boxes", fake_ocr)
    store = tmp_path / "store"

    first = load_document(path, store)
    assert first == [Page(1, "Cached Resume Text", "ocr")]
    assert len(calls) == 1
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()

    second = load_document(path, store)
    assert second == first
    assert len(calls) == 1

    cache_file = store / "pages" / f"{file_sha256(path)}.json"
    assert cache_file.exists()
    cache_file.write_text("{broken json", encoding="utf-8")
    third = load_document(path, store)
    assert third == first
    assert len(calls) == 2


def test_trailing_space_does_not_merge_columns(tmp_path):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    header = "JORDAN TAYLOR CURRICULUM VITAE RESUME"
    left = [
        "Left Column Entry Number One",
        "Left Column Entry Number Two",
        "Left Column Entry Number Three",
    ]
    right = [
        "Right Column Entry Number One",
        "Right Column Entry Number Two",
        "Right Column Entry Number Three",
    ]
    page.insert_text((50, 60), header, fontsize=20)
    for i, line in enumerate(left):
        page.insert_text((50, 140 + i * 24), line + " ", fontsize=12)
    for i, line in enumerate(right):
        page.insert_text((340, 140 + i * 24), line, fontsize=12)
    path = tmp_path / "trailing.pdf"
    doc.save(path)
    doc.close()

    pages = load_document(path, tmp_path / "store")
    assert pages[0].method == "text"
    assert pages[0].text.splitlines() == [header, *left, *right]


def test_rotated_page_keeps_columns(tmp_path):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    left = [
        "Left Column Entry One",
        "Left Column Entry Two",
        "Left Column Entry Three",
    ]
    right = [
        "Right Column Entry One",
        "Right Column Entry Two",
        "Right Column Entry Three",
    ]
    for i, line in enumerate(left):
        page.insert_text((50, 140 + i * 24), line, fontsize=12)
    for i, line in enumerate(right):
        page.insert_text((340, 140 + i * 24), line, fontsize=12)
    page.set_rotation(90)
    path = tmp_path / "rotated.pdf"
    doc.save(path)
    doc.close()

    pages = load_document(path, tmp_path / "store")
    assert pages[0].method == "text"
    assert pages[0].text.splitlines() == [*left, *right]


def test_shared_section_gap_keeps_columns_whole():
    boxes = [Box(50, 20, 545, 32, "HEADER")]
    for i in range(6):
        y0 = 42 + i * 16
        if i >= 3:
            y0 += 40
        boxes.append(Box(50, y0, 200, y0 + 12, f"Left {i + 1}"))
        boxes.append(Box(330, y0, 480, y0 + 12, f"Right {i + 1}"))
    ordered = order_boxes(boxes, 595)
    assert [b.text for b in ordered] == [
        "HEADER",
        *[f"Left {i + 1}" for i in range(6)],
        *[f"Right {i + 1}" for i in range(6)],
    ]


def test_long_trailing_spaces_do_not_split_words(tmp_path):
    left = [f"Left column entry with number {i}" for i in range(6)]
    right = [f"Right column entry with number {i}" for i in range(6)]
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for i in range(6):
        page.insert_text((50, 100 + i * 15), left[i] + " " * 45, fontsize=10)
        page.insert_text((250, 100 + i * 15), right[i], fontsize=10)
    path = tmp_path / "spaces.pdf"
    doc.save(path)
    doc.close()

    assert load_document(path, tmp_path / "store")[0].text.splitlines() == left + right


def _words_without_spaces(tmp_path, lines, gap=0.28, size=10):
    """A page set like LaTeX does it: gaps between the words, but no space characters."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    font = fitz.Font("tiro")
    for number, line in enumerate(lines):
        x = 50
        for word in line.split():
            page.insert_text((x, 100 + number * 15), word, fontsize=size, fontname="tiro")
            x += font.text_length(word, fontsize=size) + gap * size
    path = tmp_path / "latex.pdf"
    doc.save(path)
    return path


@pytest.mark.parametrize("gap", [0.2, 0.28])
def test_words_are_split_without_space_characters(tmp_path, gap):
    lines = ["Bachelor of Science in Corporate Finance", "Built LBO, DCF and AVERAGE models for 14 live transactions"]
    path = _words_without_spaces(tmp_path, lines, gap)
    assert load_document(path, tmp_path / "store")[0].text == "\n".join(lines)


def test_spaced_out_headings_stay_whole(tmp_path):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    font = fitz.Font("tiro")
    x = 50
    for letter in "EXPERIENCE":  # 10% extra room between the letters
        page.insert_text((x, 100), letter, fontsize=12, fontname="tiro")
        x += font.text_length(letter, fontsize=12) + 1.2
    page.insert_text((50, 130), "Prepared weekly liquidity reports for the whole board", fontsize=10)
    doc.save(tmp_path / "spaced.pdf")
    assert load_document(tmp_path / "spaced.pdf", tmp_path / "store")[0].text.startswith("EXPERIENCE\n")


def _traced(monkeypatch, chars):
    """The text of one line whose characters are (text, x0, x1), as PyMuPDF reports them."""
    trace = [{"type": 0, "chars": [(ord(c), 0, (x0, 10), (x0, 0, x1, 10)) for c, x0, x1 in chars]}]
    page = type("Page", (), {"get_texttrace": lambda self: trace})()
    return [box.text for box in load._pdf_line_boxes(page)]


def test_joined_letters_do_not_split_a_word(monkeypatch):
    # The second letter of a joined "ft" has no width and sits where the first one starts.
    assert _traced(monkeypatch, [("s", 0, 5), ("o", 5, 10), ("f", 10, 17), ("t", 10, 10), ("w", 17, 24)]) == ["softw"]


def test_icons_are_dropped_and_odd_hyphens_kept(monkeypatch):
    chars = [("\ufffd", 0, 10), ("\uf095", 10, 20), ("m", 23, 30), ("\xad", 30, 34), ("e", 34, 39)]
    assert _traced(monkeypatch, chars) == ["m-e"]
    assert _traced(monkeypatch, [("i", 0, 3), ("\ufb01", 3, 8), ("e", 8, 12)]) == ["ifie"]


def test_text_from_an_older_reader_is_read_again(tmp_path):
    path = _words_without_spaces(tmp_path, ["Prepared weekly liquidity reports for the whole board of directors"])
    page = load_document(path, tmp_path / "store")[0]
    cache = tmp_path / "store" / "pages" / f"{file_sha256(path)}.json"
    cache.write_text('{"pages": [{"number": 1, "text": "old", "method": "text"}]}', encoding="utf-8")
    assert load_document(path, tmp_path / "store")[0] == page


def _rows(entries, height=10):
    """Boxes from (x0, x1, y, text)."""
    return [Box(x0, y, x1, y + height, text) for x0, x1, y, text in entries]


MAIN = [(170, 560, 100 + i * 14, f"Main line {i} about the work done there") for i in range(12)]


@pytest.mark.parametrize("mirror", [False, True])
def test_a_narrow_sidebar_is_read_on_its_own(mirror):
    side = ["Skills", "Figma", "Framer", "Prototyping", "Languages", "German", "English"]
    entries = MAIN + [(30, 110, 103 + i * 17, text) for i, text in enumerate(side)]
    if mirror:
        entries = [(595 - x1, 595 - x0, y, text) for x0, x1, y, text in entries]
    texts = [box.text for box in order_boxes(_rows(entries), 595)]
    main = [text for *_, text in MAIN]
    assert texts == (main + side if mirror else side + main)


def test_a_narrow_column_of_dates_and_cities_stays_on_its_rows():
    side = ["Hanoi, Vietnam", "2019 – 2021", "Lagos, Nigeria", "2015 – 2019", "Madrid, Spain"]
    left = [(30, 400, 100 + i * 14, f"Job line {i}") for i in range(5)]
    right = [(480, 560, 100 + i * 14, text) for i, text in enumerate(side)]
    texts = [box.text for box in order_boxes(_rows(left + right), 595)]
    assert texts == [text for i in range(5) for text in (f"Job line {i}", side[i])]


def test_headings_and_labels_in_the_margin_stay_on_their_rows():
    side = ["Education", "Skills", "Tools", "Methods", "Databases", "Languages"]
    left = [(30, 110, 100 + i * 14, text) for i, text in enumerate(side)]
    texts = [box.text for box in order_boxes(_rows(left + MAIN[:6]), 595)]
    assert texts == [text for i in range(6) for text in (side[i], MAIN[i][3])]


def test_a_short_section_is_not_a_sidebar_of_its_dates():
    rows = [
        (207, 388, 45, "Marcus Thorne"),
        (220, 376, 75, "Investment Banking Analyst"),
        (199, 396, 94, "(212) 555-0173 | marcus.thorne@example.com"),
        (268, 327, 110, "New York, NY"),
        (45, 111, 136, "Education"),
        (45, 170, 160, "Hudson Valley University"),
        (459, 550, 160, "Aug 2017 – May 2021"),
        (45, 186, 172, "Bachelor of Science in Economics"),
        (474, 550, 172, "Poughkeepsie, NY"),
        (60, 121, 188, "• GPA: 3.6/4.0"),
        (60, 209, 201, "• Honors: Dean's List, six semesters"),
    ]
    assert [box.text for box in order_boxes(_rows(rows), 595)] == [row[3] for row in rows]


def test_a_short_text_page_keeps_its_own_text(tmp_path, monkeypatch):
    """Too short to trust without a look, but OCR that sees no more than the page itself adds only mistakes."""
    monkeypatch.setattr(load, "ocr_boxes", lambda image: [Box(0, 0, 90, 10, "athon running")])
    doc = fitz.open()
    doc.new_page().insert_text((50, 60), "Marathon running")
    doc.save(tmp_path / "short.pdf")
    assert load_document(tmp_path / "short.pdf", tmp_path / "s") == [Page(1, "Marathon running", "text")]


def test_a_column_of_only_dates_is_not_a_column():
    jobs = [("Senior Accountant, Sampaguita Foods", "April 2019 - Present"), ("Audit Associate, Luna", "November 2015 - March 2019"),
            ("BS Accountancy", "2011-2015")]
    boxes = [box for i, (job, dates) in enumerate(jobs)
             for box in (Box(100, 50 * i, 520, 50 * i + 20, job), Box(1000, 50 * i, 1300, 50 * i + 20, dates))]
    assert load._boxes_to_text(order_boxes(boxes, 1400)).splitlines() == [" ".join(row) for row in jobs]
