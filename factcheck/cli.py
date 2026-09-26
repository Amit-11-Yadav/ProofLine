"""Command-line interface for the live fact-checking application."""

import argparse
import json
from pathlib import Path

from factcheck.verifier import check_claim


def main() -> None:
    parser = argparse.ArgumentParser(description="Check one live claim.")
    parser.add_argument("--claim", required=True, help="Claim to verify")
    parser.add_argument(
        "--language",
        default="english",
        choices=["english", "hindi", "bengali", "codemix"],
    )
    parser.add_argument("--max-passages", type=int, default=3)
    parser.add_argument(
        "--output",
        help="Write the result JSON to this file as well as stdout",
    )
    parser.add_argument(
        "--with-justification",
        action="store_true",
        help="Make a second Ollama call for a prose justification",
    )
    args = parser.parse_args()
    result = check_claim(
        args.claim,
        language=args.language,
        max_passages=args.max_passages,
        include_justification=args.with_justification,
    )
    output_json = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(output_json + "\n", encoding="utf-8")
    print(output_json)


if __name__ == "__main__":
    main()