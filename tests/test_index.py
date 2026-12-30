import shutil

import fitz
import pytest

import src.extract as extract
from src.index import Chunk, Index, NoIndexError, build_index, chunk_pages, keyword_scores, load_index
from src.llm import LLMError
from src.load import Page, heading_name


def make_pdf(path, text):
    doc = fitz.open()
    doc.new_page().insert_textbox((50, 50, 550, 800), text, fontsize=11)
    doc.save(path)
    doc.close()


@pytest.fixture
def folders(tmp_path, llm, record):
    """raw/ holds two resumes, out/ their extracted JSON."""
    raw, out, store = tmp_path / "raw", tmp_path / "out", tmp_path / "store"
    raw.mkdir()
    make_pdf(raw / "maya.pdf", "Maya Lindqvist builds streaming pipelines in Spark for Acme Corp in Oslo")
    make_pdf(raw / "omar.pdf", "Omar Haddad is a pastry chef who runs the kitchen of a hotel in Lyon")
    llm.replies = [record(name="Maya Lindqvist"), record(name="Omar Haddad")]
    extract.extract_dir(raw, out, llm, store)
    return raw, out, store


def test_chunks_overlap_and_never_cross_pages():
    pages = [Page(1, " ".join(f"a{i}" for i in range(250)), "text"), Page(2, "b0\nb1", "text")]
    chunks = chunk_pages("x", pages, size=200, overlap=40)
    assert [(c.page, len(c.text.split())) for c in chunks] == [(1, 200), (1, 90), (2, 2)]
    assert chunks[1].text.startswith("a160 ")
    assert chunks[2].text == "b0\nb1"


def test_text_that_fits_gives_one_chunk():
    pages = [Page(1, " ".join(["w"] * 200), "text"), Page(2, "  \n", "text")]
    assert len(chunk_pages("x", pages, size=200, overlap=40)) == 1


def test_raw_extracted_and_mixed_folders_agree(folders, tmp_path, llm):
    raw, out, store = folders
    mixed = tmp_path / "mixed"
    shutil.copytree(raw, mixed)
    shutil.copy(out / "maya.json", mixed)
    for folder in (raw, out, mixed):
        index = build_index(folder, store, llm)
        assert sorted(index.records) == ["maya", "omar"]
        assert sorted(c.resume_id for c in index.chunks) == ["maya", "omar"]


def test_raw_files_not_yet_processed_are_extracted(folders, tmp_path, llm, record):
    raw, _, _ = folders
    llm.replies = [record(name="Maya Lindqvist"), record(name="Omar Haddad")]
    index = build_index(raw, tmp_path / "fresh", llm)
    assert index.records["maya"]["name"] == "Maya Lindqvist"


def test_failed_extraction_still_indexes_the_text(folders, tmp_path, llm, record):
    raw, _, _ = folders
    llm.replies = [LLMError("cut off"), record(name="Omar Haddad")]
    index = build_index(raw, tmp_path / "fresh", llm)
    assert index.records["maya"]["name"] is None
    assert "Spark" in index.pages["maya"][0].text


def test_second_build_replaces_the_first(folders, tmp_path, llm):
    raw, out, store = folders
    build_index(out, store, llm)
    (out / "omar.json").unlink()
    build_index(out, store, llm)
    assert list(load_index(store, llm).records) == ["maya"]


def test_missing_page_cache_is_rebuilt_or_skipped(folders, llm, capsys):
    raw, out, store = folders
    shutil.rmtree(store / "pages")
    (raw / "omar.pdf").unlink()
    index = build_index(out, store, llm)
    assert list(index.records) == ["maya"]
    assert "omar" in capsys.readouterr().err


def test_unrelated_json_is_ignored(folders, llm, capsys):
    _, out, store = folders
    (out / "notes.json").write_text('{"hello": 1}', encoding="utf-8")
    (out / "broken.json").write_text("{", encoding="utf-8")
    assert sorted(build_index(out, store, llm).records) == ["maya", "omar"]


def test_loaded_index_equals_the_built_one(folders, llm):
    _, out, store = folders
    built, loaded = build_index(out, store, llm), load_index(store, llm)
    assert (built.records, built.pages, built.chunks) == (loaded.records, loaded.pages, loaded.chunks)
    assert (built.vectors == loaded.vectors).all()


def test_missing_or_mismatched_index_is_explained(folders, tmp_path, llm):
    _, out, store = folders
    with pytest.raises(NoIndexError, match="run.py index"):
        load_index(tmp_path / "nowhere", llm)
    build_index(out, store, llm)
    llm.embed_model = "another"
    with pytest.raises(NoIndexError, match="another"):
        load_index(store, llm)


def test_name_is_embedded_but_not_stored(folders, llm):
    _, out, store = folders
    llm.embedded.clear()
    index = build_index(out, store, llm)
    assert llm.embedded[0].startswith("Maya Lindqvist | ")
    assert not index.chunks[0].text.startswith("Maya Lindqvist | ")


def test_keyword_scores_prefer_rare_whole_words():
    texts = ["Python and SQL, GPA 3.5/4.0", "Python, Java and C", "JavaScript, C++ and C#"]
    gpa = keyword_scores("Who has a good GPA?", texts)
    assert gpa[0] > 0 and gpa[1:] == [0, 0]
    assert [score > 0 for score in keyword_scores("Who knows C++?", texts)] == [False, False, True]
    assert [score > 0 for score in keyword_scores("Who knows Java?", texts)] == [False, True, False]
    assert keyword_scores("Who is there?", texts) == [0, 0, 0]
    both = keyword_scores("Python GPA", texts)
    assert both[0] > both[1] > both[2]


def test_an_exact_word_lifts_a_chunk_that_the_vectors_miss(llm):
    chunks = [Chunk(f"r{i}", 1, "candidate profile") for i in range(8)] + [Chunk("gpa", 1, "Zed GPA 3.5")]
    vectors = llm.embed(["good candidate"] * 8 + ["other"])
    index = Index(records={}, pages={}, chunks=chunks, vectors=vectors)
    assert index.rank_by_meaning("good candidate GPA", llm)[-1].resume_id == "gpa"
    assert index.rank("good candidate GPA", llm)[0].resume_id == "gpa"


def cut(*texts):
    pages = [Page(i, text, "text") for i, text in enumerate(texts, 1)]
    return [(c.section, c.text) for c in chunk_pages("x", pages)]


def test_each_section_and_dated_job_is_a_piece():
    assert cut("Ann Lee\nWelder\nWork Experience\nWelder, Acme 2019 - Present\nWelds.\nCook, Bistro Jan 2015 – Mar 2019\n"
               "Cooks.\nEDUCATION\nOslo College 2010 - 2014\nGPA 3.5/4.0") == [
        ("", "Ann Lee\nWelder"),
        ("work experience", "Work Experience\nWelder, Acme 2019 - Present\nWelds."),
        ("work experience", "Cook, Bistro Jan 2015 – Mar 2019\nCooks."),
        ("education", "EDUCATION\nOslo College 2010 - 2014\nGPA 3.5/4.0"),
    ]


def test_a_section_goes_on_over_the_page():
    assert cut("Experience\nWelder, Acme", "Cook, Bistro 2015 - 2019\nSkills\nMIG") == [
        ("experience", "Experience\nWelder, Acme"), ("experience", "Cook, Bistro 2015 - 2019"), ("skills", "Skills\nMIG")]


@pytest.mark.parametrize("line, section", [
    ("Educati on", "education"), ("Certi ﬁcati ons", "certifications"), ("Licences and Certificates:", "licences and certificates"),
    ("Project Manager", ""), ("Languages: Python, SQL", ""), ("Work", ""), ("Team leadership", ""),
])
def test_headings(line, section):
    assert heading_name(line) == section


def test_dates_torn_from_their_job_stay_together():
    assert len(cut("Experience\nWelder\nCook\nMay 2017 - Present\n2012 - 2017")) == 1


def test_a_heading_without_text_joins_the_next_piece():
    assert cut("Work History\nSkills\nWelder, Acme\nMIG") == [("work history, skills", "Work History\nSkills\nWelder, Acme\nMIG")]


def test_an_employer_above_the_dates_stays_with_its_job():
    text = (
        "Experience\nCalder Capital New York, NY\nAssociate Jul 2024 – Present\n• Leads mergers in\nhealthcare.\n"
        "Northgate Securities Stamford, CT\nIntern Jun 2020 – Aug 2020\n• Covered banks.\nLeadership\nTreasurer"
    )
    pieces = [chunk.text for chunk in chunk_pages("a", [Page(1, text, "text")])]
    assert pieces == [
        "Experience\nCalder Capital New York, NY\nAssociate Jul 2024 – Present\n• Leads mergers in\nhealthcare.",
        "Northgate Securities Stamford, CT\nIntern Jun 2020 – Aug 2020\n• Covered banks.",
        "Leadership\nTreasurer",
    ]


def test_a_line_above_the_dates_belongs_to_the_job_before_it_when_dates_come_first():
    text = "Experience\nIntern, Acme 2019 – 2020\nTested the shop\nEngineer, Bolt 2020 – 2022\nBuilt the app"
    pieces = [chunk.text for chunk in chunk_pages("a", [Page(1, text, "text")])]
    assert pieces == ["Experience\nIntern, Acme 2019 – 2020\nTested the shop", "Engineer, Bolt 2020 – 2022\nBuilt the app"]
