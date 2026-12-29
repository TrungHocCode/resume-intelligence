import shutil

import fitz
import pytest

import src.extract as extract
from src.index import NoIndexError, build_index, chunk_pages, load_index
from src.llm import LLMError
from src.load import Page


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
