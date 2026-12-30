"""Command line entry point. See README.md."""

import argparse
import re
import sys
from pathlib import Path

from src.answer import answer_question, ask_file
from src.evaluate import EvalError, STORE as EVAL_STORE, run_eval
from src.extract import extract_dir
from src.index import NoIndexError, build_index, load_index
from src.llm import LLM, LLMError, ROOT
from src.load import list_resumes

STORE = ROOT / ".store"
SMALL_TALK = re.compile(r"(hi|hello|hey|help|thanks|thank you|ok|okay|good (morning|afternoon|evening))( there)?\W*", re.I)
CHAT_HELP = """Hello! Ask me about the candidates, for example:
  Who knows Python?
  What is <name>'s email address?
  Compare <name> and <name>."""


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


def _job_description() -> str:
    path = ROOT / "job_description.md"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def ask(args: argparse.Namespace) -> None:
    if not args.questions.is_file():
        sys.exit(f"error: questions file not found: {args.questions}")
    with LLM() as llm:
        loaded = load_index(STORE, llm)
        llm.count_tokens("ready?")  # a broken model setup stops here, not once per question
        failed = ask_file(args.questions, args.output, loaded, llm, _job_description())
    print(f"Answers written to {args.output}" + (f", {failed} questions failed" if failed else ""))


def chat(args: argparse.Namespace) -> None:
    job = _job_description()
    with LLM() as llm:
        loaded = load_index(STORE, llm)
        print("Loading the models...")
        llm.count_tokens("ready?")
        print(f"Ask about the {len(loaded.records)} indexed resumes. Each question is answered on its own, "
              "so name the candidate every time.\nType exit to quit.")
        try:
            while (question := input("\nYou: ").strip()).lower() not in ("exit", "quit"):
                if not question:
                    continue
                if SMALL_TALK.fullmatch(question):
                    print(f"\n{CHAT_HELP}")
                    continue
                try:
                    reply = answer_question(None, question, loaded, llm, job)
                except LLMError as exc:
                    print(f"This question failed: {exc}")
                    continue
                print(f"\n{reply['answer']}")
                for source in reply["citations"]:
                    print(f"  [{source['resume_id']}, page {source['page']}] \"{source['quote']}\"")
        except (EOFError, KeyboardInterrupt):  # Ctrl+Z, Ctrl+D or Ctrl+C
            print()


def evaluate(args: argparse.Namespace) -> None:
    metrics = run_eval(args.labels, args.output, args.split, args.resumes)
    labels, qa = metrics["labels"], metrics["qa"]["all"]
    system = metrics["retrieval"]["all"]["system"]
    print(f"Extraction F1, all fields:  {metrics['extraction']['all']['all_fields']['f1']}")
    print(f"Retrieval Recall@5 and MRR: {system['recall@5']}, {system['mrr']}")
    print(f"Answer correctness:         {qa['answer_correctness']}")
    print(f"Citation accuracy:          {qa['citation_accuracy']}")
    print(f"Correct refusal rate:       {qa['correct_refusal_rate']}")
    print(f"All metrics: {args.output}\nEvery answer and record: {EVAL_STORE / 'details.json'}")
    failed = metrics["failures"]
    if failed["resumes"] or failed["questions"]:
        print(f"warning: the system failed on {failed}", file=sys.stderr)
    if labels["resumes_unchecked"] or labels["questions_unchecked"]:
        print(
            f"warning: scores are provisional, no person has checked {labels['resumes_unchecked']} of "
            f"{labels['resumes']} resume labels and {labels['questions_unchecked']} of "
            f"{labels['questions']} question labels", file=sys.stderr,
        )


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

    command = commands.add_parser("chat", help="type questions and read cited answers")
    command.set_defaults(run=chat)

    command = commands.add_parser("eval", help="score the whole system on the labeled dataset")
    command.add_argument("--labels", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--split", choices=["all", "dev"], default="all", help="dev leaves the held-out labels unscored")
    command.add_argument("--resumes", type=Path, help="the labeled resumes, data/resumes by default")
    command.set_defaults(run=evaluate)

    args = parser.parse_args()
    if "input" in args and not args.input.is_dir():
        sys.exit(f"error: input folder not found: {args.input}")
    try:
        args.run(args)
    except (LLMError, NoIndexError, EvalError) as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
