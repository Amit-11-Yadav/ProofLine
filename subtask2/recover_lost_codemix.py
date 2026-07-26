"""
recover_lost_codemix.py — one-off recovery script.

retry_flagged.py's data-loss bug (fixed in the patched retry_flagged.py)
overwrote Codemix_subtask2_needs_review.json with only the entries that
were part of a --limit-truncated batch, silently dropping every other
flagged claim that existed in the file at the time. This reconstructs
those missing claims from the original test file (which still has the
full claim text) and puts them back into needs_review.json so the next
retry_flagged.py run can attempt them again.

Run this from your repo root (Windows cmd):
    python recover_lost_codemix.py ^
        --test_claims "data/Test SubTask 2/subtask2_codemix_test.json" ^
        --main subtask2/outputs/Codemix_subtask2.json ^
        --review subtask2/outputs/Codemix_subtask2_needs_review.json
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_claims", required=True)
    parser.add_argument("--main", required=True)
    parser.add_argument("--review", required=True)
    args = parser.parse_args()

    with open(args.test_claims, "r", encoding="utf-8") as f:
        all_claims = json.load(f)

    with open(args.main, "r", encoding="utf-8") as f:
        main_records = json.load(f)
    main_ids = {r["ID"] for r in main_records}

    review_path = Path(args.review)
    if review_path.exists():
        with open(review_path, "r", encoding="utf-8") as f:
            review_records = json.load(f)
    else:
        review_records = []
    review_ids = {r["ID"] for r in review_records}

    accounted_for = main_ids | review_ids
    missing = [c for c in all_claims if c["ID"] not in accounted_for]

    print(f"Total test claims: {len(all_claims)}")
    print(f"In main submission: {len(main_ids)}")
    print(f"In review file: {len(review_ids)}")
    print(f"Missing (unaccounted for): {len(missing)}")

    if not missing:
        print("Nothing to recover — all claim IDs are accounted for.")
        return

    for c in missing:
        review_records.append({
            "ID": c["ID"],
            "Text": c.get("Text") or c.get("text") or "",
            "Reason": "no_evidence_retrieved",
        })

    with open(review_path, "w", encoding="utf-8") as f:
        json.dump(review_records, f, ensure_ascii=False, indent=2)

    print(f"Recovered {len(missing)} claims back into {review_path} "
          f"(review file now has {len(review_records)} entries). "
          f"Run the patched retry_flagged.py against it (WITHOUT --limit, "
          f"or with a limit high enough to cover them all in one pass, "
          f"now that the truncation bug is fixed).")


if __name__ == "__main__":
    main()
