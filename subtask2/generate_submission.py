"""
subtask2/generate_submission.py — Step 10 of the plan: produces one of the
4 required Subtask 2 JSON submission files, running the real pipeline:

    claim
      -> retrieve_evidence()      [Step 7: search + Wikipedia + fetch + dedup]
      -> summarize_evidence()     [Step 8: Ollama-grounded summary]
      -> VeracityClassifier.predict()  [Step 9: reused Subtask 1 mDeBERTa]
      -> justify_prediction()     [Step 9: Ollama justification]

Required environment variables (Windows cmd):
    set SERPER_API_KEY=your_key_here
    set OLLAMA_MODEL=llama3.1:8b
    set OLLAMA_HOST=http://localhost:11434

Usage (run from the repo root, once per language):
    python -m subtask2.generate_submission ^
        --test_claims "data/Test SubTask 2/subtask2_english_test.json" ^
        --language english ^
        --output subtask2/outputs/English_subtask2.json

Then validate:
    python subtask1/validate_submission.py --subtask 2 ^
        --submission subtask2/outputs/English_subtask2.json ^
        --test_claims "data/Test SubTask 2/subtask2_english_test.json"
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from subtask2.retrieval import (
    retrieve_evidence, load_claims, write_submission, write_review_flags, detect_language,
)
from subtask2.summarize import summarize_evidence, justify_prediction, has_sufficient_evidence
from subtask2.classify import VeracityClassifier


def _load_existing_records(path: str):
    """If path already has partial results (from a previous crashed run),
    load them so we can resume instead of starting over. Used for both the
    main submission file and the companion needs-review file."""
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            existing = json.load(f)
        return {rec["ID"]: rec for rec in existing}
    except (json.JSONDecodeError, KeyError) as exc:
        print(f"[warn] could not load existing records from {p}: {exc}. "
              "Starting fresh for this file.")
        return {}


def _review_path_for(output_path: str) -> str:
    return str(Path(output_path).with_name(Path(output_path).stem + "_needs_review.json"))


def _format_hms(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def generate_subtask2_submission(
    test_claims_path: str,
    output_path: str,
    language: str = None,
    sleep_between: float = 0.5,
    limit: int = None,
    resume: bool = True,
):
    claims = load_claims(test_claims_path)
    if limit:
        claims = claims[:limit]

    review_path = _review_path_for(output_path)
    existing = _load_existing_records(output_path) if resume else {}
    existing_flagged = _load_existing_records(review_path) if resume else {}
    if existing:
        print(f"[resume] found {len(existing)} already-completed records in {output_path}")
    if existing_flagged:
        print(f"[resume] found {len(existing_flagged)} already-flagged records in {review_path}")

    classifier = VeracityClassifier()
    records = []
    flagged_records = list(existing_flagged.values())

    total = len(claims)
    run_start = time.monotonic()
    # Rolling average over the last N *actually processed* (non-skipped)
    # claims — skipped/resumed claims don't reflect real per-claim cost,
    # so they're excluded from the ETA calculation.
    recent_durations = []
    ROLLING_WINDOW = 15

    for i, entry in enumerate(claims):
        claim_id = entry["ID"]

        if claim_id in existing:
            records.append(existing[claim_id])
            elapsed = time.monotonic() - run_start
            print(f"[{i + 1}/{total}] {claim_id} -> (skipped, already done) "
                  f"| elapsed {_format_hms(elapsed)}")
            continue

        if claim_id in existing_flagged:
            elapsed = time.monotonic() - run_start
            print(f"[{i + 1}/{total}] {claim_id} -> (skipped, already flagged for review) "
                  f"| elapsed {_format_hms(elapsed)}")
            continue

        claim_start = time.monotonic()

        claim_text = entry.get("Text") or entry.get("text") or ""
        lang = language or detect_language(claim_id)

        try:
            passages = retrieve_evidence(claim_text, language=lang)
        except RuntimeError:
            # Missing API key — fail loudly and stop, rather than silently
            # writing fabricated placeholder evidence like the old draft did.
            raise
        except Exception as exc:
            print(f"[warn] retrieval failed for {claim_id}: {exc}")
            passages = []

        summary = summarize_evidence(claim_text, passages)

        claim_duration = time.monotonic() - claim_start
        elapsed = time.monotonic() - run_start

        if not has_sufficient_evidence(summary):
            # No real evidence was found (even after the unrestricted
            # fallback search in retrieve_evidence()). Do NOT ask the
            # classifier for a label and do NOT ask the LLM for a
            # justification — there's nothing for either to be grounded in,
            # and forcing an output here is exactly the bug being fixed.
            # Flag it for a human to go find evidence for instead.
            flagged_records.append({
                "ID": claim_id,
                "Text": claim_text,
                "Reason": "no_evidence_retrieved",
            })
            write_review_flags(output_path, flagged_records)

            print(f"[{i + 1}/{total}] {claim_id} -> FLAGGED (no evidence found) "
                  f"| this claim {claim_duration:.1f}s | elapsed {_format_hms(elapsed)}")
            time.sleep(sleep_between)
            continue

        label, confidence = classifier.predict(claim_text, summary)
        justification = justify_prediction(claim_text, summary, label)

        records.append({
            "ID": claim_id,
            "Evidence": summary,
            "Prediction": label,
            "Justification": justification,
        })

        recent_durations.append(claim_duration)
        if len(recent_durations) > ROLLING_WINDOW:
            recent_durations.pop(0)

        avg_per_claim = sum(recent_durations) / len(recent_durations)
        remaining_claims = total - (i + 1)
        eta_seconds = avg_per_claim * remaining_claims

        print(
            f"[{i + 1}/{total}] {claim_id} -> {label} "
            f"| this claim {claim_duration:.1f}s "
            f"| elapsed {_format_hms(elapsed)} "
            f"| ETA remaining {_format_hms(eta_seconds)}"
        )

        # Save after every claim so a crash/rate-limit later in the run
        # never loses everything completed so far.
        write_submission(output_path, records)

        time.sleep(sleep_between)  # be polite to free-tier API rate limits

    write_submission(output_path, records)
    total_elapsed = time.monotonic() - run_start
    print(f"\nWrote {len(records)} records to {output_path} "
          f"(total time: {_format_hms(total_elapsed)})")
    if flagged_records:
        print(f"Flagged {len(flagged_records)} claims with no retrievable evidence "
              f"to {review_path} — these need evidence found manually (or a wider "
              f"search) before they can get a real SUPPORTS/REFUTES label. They are "
              f"NOT included in {output_path}, so the submission file is currently "
              f"incomplete for these IDs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_claims", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--language", default=None, choices=["english", "hindi", "bengali", "codemix"])
    parser.add_argument("--sleep", type=float, default=0.5, help="Seconds to sleep between claims.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N claims (for testing).")
    parser.add_argument("--no-resume", action="store_true",
                         help="Ignore any existing partial output and start fresh.")
    args = parser.parse_args()

    generate_subtask2_submission(
        args.test_claims, args.output,
        language=args.language, sleep_between=args.sleep, limit=args.limit,
        resume=not args.no_resume,
    )
