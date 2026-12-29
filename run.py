"""Command line entry point. See README.md."""

import argparse
import sys
from pathlib import Path

from src.extract import extract_dir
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


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # file names may not fit the console encoding
    parser = argparse.ArgumentParser(description="Resume Intelligence System")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("extract", help="write one JSON file per resume")
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=extract)

    args = parser.parse_args()
    if "input" in args and not args.input.is_dir():
        sys.exit(f"error: input folder not found: {args.input}")
    try:
        args.run(args)
    except LLMError as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
