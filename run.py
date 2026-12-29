"""Command line entry point. See README.md."""

import argparse
import sys
from pathlib import Path

from src.answer import ask_file
from src.extract import extract_dir
from src.index import NoIndexError, build_index, load_index
from src.llm import LLM, LLMError, ROOT
from src.load import list_resumes

STORE = ROOT / ".store"


def extract(args: argparse.Namespace) -> None:
    total = len(list_resumes(args.input))
    if not total:
        sys.exit(f"error: no PDF, JPG or PNG files in {args.input}")
    with LLM() as llm:
        llm.count_tokens("ready?")  # a broken model setup stops here, not once per resume
        done = extract_dir(args.input, args.output, llm, STORE)
    print(f"Extracted {done} of {total} resumes to {args.output}")
    if not done:
        sys.exit("error: no resume could be read")


def index(args: argparse.Namespace) -> None:
    with LLM() as llm:
        built = build_index(args.input, STORE, llm)
    print(f"Indexed {len(built.records)} resumes in {len(built.chunks)} chunks")


def ask(args: argparse.Namespace) -> None:
    if not args.questions.is_file():
        sys.exit(f"error: questions file not found: {args.questions}")
    job = ROOT / "job_description.md"
    with LLM() as llm:
        loaded = load_index(STORE, llm)
        llm.count_tokens("ready?")  # a broken model setup stops here, not once per question
        failed = ask_file(
            args.questions, args.output, loaded, llm,
            job.read_text(encoding="utf-8") if job.is_file() else "",
        )
    print(f"Answers written to {args.output}" + (f", {failed} questions failed" if failed else ""))


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # file names may not fit the console encoding
    parser = argparse.ArgumentParser(description="Resume Intelligence System")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("extract", help="write one JSON file per resume")
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=extract)

    command = commands.add_parser("index", help="make extracted and raw resumes searchable")
    command.add_argument("--input", type=Path, required=True)
    command.set_defaults(run=index)

    command = commands.add_parser("ask", help="answer a JSONL file of questions")
    command.add_argument("--questions", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=ask)

    args = parser.parse_args()
    if "input" in args and not args.input.is_dir():
        sys.exit(f"error: input folder not found: {args.input}")
    try:
        args.run(args)
    except (LLMError, NoIndexError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
