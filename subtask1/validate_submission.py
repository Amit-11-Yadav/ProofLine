"""
validate_submission.py — checks a generated submission file against the
IndicClaimVer@FIRE-2026 rules, BEFORE you submit. Catches the same kinds
of mistakes the official evaluation script would reject for:
  - invalid JSON / not UTF-8
  - missing, duplicate, or unknown claim IDs
  - missing required fields
  - invalid prediction labels
  - empty evidence/justification fields
  - (Subtask 1 only) wrong evidence text or wrong evidence-list length

Usage:
    python validate_submission.py --subtask 1 --submission path/to/English_subtask1.json \
        --test_claims path/to/subtask1_english_test.json --evidence_pool path/to/evidence_pool_test.json

    python validate_submission.py --subtask 2 --submission path/to/English_subtask2.json \
        --test_claims path/to/subtask2_english_test.json
"""

import argparse
import json
from pathlib import Path

from data_loader import load_json, load_evidence_pool, load_claims_only

VALID_LABELS = {"SUPPORTS", "REFUTES"}


def validate_subtask1(submission_path, test_claims_path, evidence_pool_path):
    errors = []

    try:
        submission = load_json(submission_path)
    except json.JSONDecodeError as e:
        return [f"File is not valid JSON: {e}"]
    except FileNotFoundError as e:
        return [str(e)]

    if not isinstance(submission, list):
        return ["Submission must be a JSON array (a list of objects)."]

    test_claims = load_claims_only(test_claims_path)
    expected_ids = {c["id"] for c in test_claims}
    evidence_pool = load_evidence_pool(evidence_pool_path)
    valid_evidence_texts = set(evidence_pool.values())

    seen_ids = set()
    for i, entry in enumerate(submission):
        prefix = f"Entry #{i}"

        if "ID" not in entry:
            errors.append(f"{prefix}: missing 'ID' field.")
            continue
        entry_id = entry["ID"]
        prefix = f"Entry '{entry_id}'"

        if entry_id in seen_ids:
            errors.append(f"{prefix}: duplicate ID.")
        seen_ids.add(entry_id)

        if entry_id not in expected_ids:
            errors.append(f"{prefix}: ID not found in the test claim set (unknown ID).")

        # top_3_evidence field
        evidences = entry.get("top_3_evidence") or entry.get("top-3-evidences")
        if evidences is None:
            errors.append(f"{prefix}: missing 'top_3_evidence' field.")
        elif not isinstance(evidences, list) or len(evidences) != 3:
            errors.append(f"{prefix}: 'top_3_evidence' must contain exactly 3 items, got {evidences!r}.")
        else:
            for ev in evidences:
                if not ev or not str(ev).strip():
                    errors.append(f"{prefix}: empty evidence text is not permitted.")
                elif ev not in valid_evidence_texts:
                    errors.append(
                        f"{prefix}: evidence text does not exactly match any entry in the evidence pool "
                        f"(check for whitespace/typo differences): {ev[:80]!r}..."
                    )

        # Prediction field
        pred = entry.get("Prediction")
        if pred is None:
            errors.append(f"{prefix}: missing 'Prediction' field.")
        elif pred not in VALID_LABELS:
            errors.append(f"{prefix}: invalid Prediction label {pred!r}, must be exactly 'SUPPORTS' or 'REFUTES'.")

    missing_ids = expected_ids - seen_ids
    if missing_ids:
        errors.append(f"Missing predictions for {len(missing_ids)} claim IDs, e.g. {list(missing_ids)[:5]}")

    return errors


def validate_subtask2(submission_path, test_claims_path):
    errors = []

    try:
        submission = load_json(submission_path)
    except json.JSONDecodeError as e:
        return [f"File is not valid JSON: {e}"]
    except FileNotFoundError as e:
        return [str(e)]

    if not isinstance(submission, list):
        return ["Submission must be a JSON array (a list of objects)."]

    test_claims = load_claims_only(test_claims_path)
    expected_ids = {c["id"] for c in test_claims}

    seen_ids = set()
    for i, entry in enumerate(submission):
        prefix = f"Entry #{i}"

        if "ID" not in entry:
            errors.append(f"{prefix}: missing 'ID' field.")
            continue
        entry_id = entry["ID"]
        prefix = f"Entry '{entry_id}'"

        if entry_id in seen_ids:
            errors.append(f"{prefix}: duplicate ID.")
        seen_ids.add(entry_id)

        if entry_id not in expected_ids:
            errors.append(f"{prefix}: ID not found in the test claim set (unknown ID).")

        for field in ("Evidence", "Prediction", "Justification"):
            if field not in entry:
                errors.append(f"{prefix}: missing '{field}' field.")
            elif not str(entry[field]).strip():
                errors.append(f"{prefix}: '{field}' field is empty.")

        pred = entry.get("Prediction")
        if pred is not None and pred not in VALID_LABELS:
            errors.append(f"{prefix}: invalid Prediction label {pred!r}, must be exactly 'SUPPORTS' or 'REFUTES'.")

        justification = entry.get("Justification", "")
        word_count = len(str(justification).split())
        if word_count and not (90 <= word_count <= 130):
            # Soft warning, not a hard error — the 100-120 word rule has some natural give.
            errors.append(
                f"{prefix}: WARNING — Justification is {word_count} words (target is 100-120)."
            )

    missing_ids = expected_ids - seen_ids
    if missing_ids:
        errors.append(f"Missing predictions for {len(missing_ids)} claim IDs, e.g. {list(missing_ids)[:5]}")

    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate an IndicClaimVer submission file.")
    parser.add_argument("--subtask", choices=["1", "2"], required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--test_claims", required=True)
    parser.add_argument("--evidence_pool", help="Required for Subtask 1 only.")
    args = parser.parse_args()

    if args.subtask == "1":
        if not args.evidence_pool:
            raise SystemExit("--evidence_pool is required for --subtask 1")
        errs = validate_subtask1(args.submission, args.test_claims, args.evidence_pool)
    else:
        errs = validate_subtask2(args.submission, args.test_claims)

    if not errs:
        print(f"✅ {args.submission} passed all checks.")
    else:
        print(f"❌ {args.submission} — {len(errs)} issue(s) found:\n")
        for e in errs:
            print(" -", e)
