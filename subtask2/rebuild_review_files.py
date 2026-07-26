"""
rebuild_review_files.py — recovers the deleted '<Lang>_subtask2_needs_review.json'
files WITHOUT needing the originals.

Why this works: those files never contained anything you can't recompute.
retry_flagged.py only reads them to know which IDs still need retrying, and
that's exactly "every ID in the test-claims file that is not already a real
record in the output file." So the fix is a diff, not a restore.

Run once per language from the repo root (same folder as generate_submission.py
is normally run from):

    python rebuild_review_files.py \
        --test_claims "data/Test SubTask 2/subtask2_bengali_test.json" \
        --output subtask2/outputs/Bengali_subtask2.json

This writes subtask2/outputs/Bengali_subtask2_needs_review.json with one
entry per missing ID (Reason: "recovered_after_flagged_folder_deleted"), in
the exact shape retry_flagged.py expects. After running this for all four
languages, `python -m subtask2.retry_flagged --output ... --language ...`
works exactly as before — nothing else needs to change.
"""

import argparse
import json
from pathlib import Path


def load_json_list(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rebuild(test_claims_path: str, output_path: str):
    claims = load_json_list(test_claims_path)
    existing = load_json_list(output_path) if Path(output_path).exists() else []
    done_ids = {rec["ID"] for rec in existing}

    missing = [c for c in claims if c["ID"] not in done_ids]

    review_path = str(Path(output_path).with_name(Path(output_path).stem + "_needs_review.json"))
    flagged = [
        {
            "ID": c["ID"],
            "Text": c.get("Text") or c.get("text") or "",
            "Reason": "recovered_after_flagged_folder_deleted",
        }
        for c in missing
    ]

    Path(review_path).parent.mkdir(parents=True, exist_ok=True)
    with open(review_path, "w", encoding="utf-8") as f:
        json.dump(flagged, f, ensure_ascii=False, indent=2)

    print(f"{Path(test_claims_path).name}: {len(claims)} total, "
          f"{len(done_ids)} already done, {len(missing)} missing.")
    print(f"Wrote {review_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_claims", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rebuild(args.test_claims, args.output)
