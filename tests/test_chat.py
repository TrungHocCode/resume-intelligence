import pytest

import run
from src.index import NoIndexError, build_index
from src.llm import LLMError
from src.load import Page


@pytest.fixture
def chat(tmp_path, monkeypatch, capsys, llm, record):
    """Types the given lines into the chat and returns what it prints."""
    (tmp_path / "ann.pdf").write_text("x")
    pages = lambda path, store, read_image: [Page(1, "Ann Lee\nWelder at Acme", "text")]  # noqa: E731
    monkeypatch.setattr("src.extract.load_document", pages)
    monkeypatch.setattr("src.index.load_document", pages)
    monkeypatch.setattr(run, "STORE", tmp_path / "store")
    monkeypatch.setattr(run, "LLM", lambda: llm)
    monkeypatch.setattr(type(llm), "__enter__", lambda self: self, raising=False)
    monkeypatch.setattr(type(llm), "__exit__", lambda self, *exc: None, raising=False)
    llm.replies = [record(name="Ann Lee")]
    build_index(tmp_path, tmp_path / "store", llm)

    def type_lines(*lines):
        typed = iter(lines)

        def fake_input(prompt):
            line = next(typed, EOFError)
            if isinstance(line, str):
                return line
            raise line

        monkeypatch.setattr("builtins.input", fake_input)
        run.chat(None)
        return capsys.readouterr().out

    return type_lines


def reply(answer):
    return {"citations": [{"resume_id": "ann", "quote": "Welder at Acme"}], "answerable": True, "answer": answer}


def test_answer_is_shown_with_its_source(chat, llm):
    llm.replies = [reply("Ann Lee is a welder.")]
    out = chat("What does Ann Lee do?", "exit")
    assert "Ann Lee is a welder." in out
    assert '[ann, page 1] "Welder at Acme"' in out


def test_blank_lines_are_ignored_and_ctrl_c_or_end_of_input_quits(chat, llm):
    chat("", "  ", KeyboardInterrupt)
    chat()
    assert llm.prompts[1:] == []  # only the extraction reached the model


def test_a_greeting_gets_help_and_does_not_reach_the_model(chat, llm):
    assert "Ask me about the candidates" in chat("hi", "Hello!", "thank you")
    assert len(llm.prompts) == 1  # the extraction
    llm.replies = [reply("Nobody called Hi.")]
    assert "Nobody called Hi." in chat("Hi, who is a welder?")


def test_a_failed_question_does_not_end_the_chat(chat, llm):
    llm.replies = [LLMError("too long"), reply("Ann Lee is a welder.")]
    out = chat("First?", "Second?", "quit")
    assert "too long" in out and "Ann Lee is a welder." in out


def test_chat_without_an_index_says_what_to_do(chat, monkeypatch, tmp_path):
    monkeypatch.setattr(run, "STORE", tmp_path / "empty")
    with pytest.raises(NoIndexError, match="run.py index"):
        chat("Anyone?")
