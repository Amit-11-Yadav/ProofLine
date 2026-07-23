"""
data_loader.py — Step 2 of the IndicClaimVer@FIRE-2026 project.

Loads all the provided data files (train/dev/test claims, evidence pools)
into simple, consistent Python structures, so every later script
(retrieval, classification, submission generation) can rely on one
clean interface instead of re-parsing raw JSON everywhere.

Handles the one known schema quirk in the data:
  - train/dev evidence_pool.json uses the key "Evidence" (capital E)
  - test evidence_pool_test.json uses the key "evidence" (lowercase e)
This loader normalizes both to the same internal representation.
"""

import json
from pathlib import Path


def resolve_path(path, repo_root=None):
    """Resolve a path relative to the project root or the current working directory."""
    path = Path(path).expanduser()
    if path.is_absolute():
        return path

    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    candidates = [
        repo_root / path,
        Path.cwd() / path,
        Path(__file__).resolve().parent / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def resolve_data_root(data_root):
    """Support both the old root layout and the new data/ layout."""
    root = Path(data_root).expanduser()
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()

    candidates = [root, root / "data", root / "IndicClaimVer@FIRE"]
    for candidate in candidates:
        if (candidate / "SubTask 1").exists() or (candidate / "Test SubTask 1").exists():
            return candidate
    return root


def load_json(path):
    """Load any JSON file as UTF-8. Raises a clear error if the file is missing."""
    path = resolve_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Expected data file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_evidence_pool(path):
    """
    Load an evidence pool file and return it as a dict: {evidence_id: evidence_text}.
    Works regardless of whether the file uses "Evidence" or "evidence" as the key
    (train/dev pool vs. test pool use different casing).
    """
    raw = load_json(path)
    pool = {}
    for entry in raw:
        evidence_id = entry["ID"]
        # Accept either capitalization of the evidence text field.
        if "Evidence" in entry:
            text = entry["Evidence"]
        elif "evidence" in entry:
            text = entry["evidence"]
        else:
            raise KeyError(
                f"Entry {evidence_id} has neither 'Evidence' nor 'evidence' key: {entry.keys()}"
            )
        pool[evidence_id] = text
    return pool


def load_subtask1_labeled(path):
    """
    Load train_subtask1.json or dev_subtask1.json.
    Returns a list of dicts: {"id", "text", "gold_evidence", "label"}.
    """
    raw = load_json(path)
    out = []
    for entry in raw:
        out.append(
            {
                "id": entry["ID"],
                "text": entry["Text"],
                "gold_evidence": entry.get("Evidence"),
                "label": entry.get("Label"),
            }
        )
    return out


def load_claims_only(path):
    """
    Load a test claims file (Subtask 1 or Subtask 2 test sets, or dev_subtask2.json).
    Returns a list of dicts: {"id", "text", "label"} — label is None if not present
    (true for all test files; present for dev_subtask2.json).
    """
    raw = load_json(path)
    out = []
    for entry in raw:
        out.append(
            {
                "id": entry["ID"],
                "text": entry["Text"],
                "label": entry.get("Label"),
            }
        )
    return out


if __name__ == "__main__":
    # Quick self-test against the real data, so you can confirm this script
    # works on your machine before anything downstream depends on it.
    import argparse

    parser = argparse.ArgumentParser(description="Sanity-check the data loader against the dataset folder.")
    parser.add_argument(
        "--data_root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Path to the folder that contains 'SubTask 1', 'SubTask 2', 'Test SubTask 1', 'Test SubTask 2'",
    )
    args = parser.parse_args()
    root = resolve_data_root(args.data_root)
    print(f"Using data root: {root}")

    print("Loading train_subtask1.json ...")
    train1 = load_subtask1_labeled(root / "SubTask 1" / "train_subtask1.json")
    print(f"  {len(train1)} examples. First: {train1[0]}")

    print("Loading dev_subtask1.json ...")
    dev1 = load_subtask1_labeled(root / "SubTask 1" / "dev_subtask1.json")
    print(f"  {len(dev1)} examples.")

    print("Loading evidence_pool.json (train/dev pool) ...")
    pool = load_evidence_pool(root / "SubTask 1" / "evidence_pool.json")
    print(f"  {len(pool)} evidence entries.")

    print("Loading evidence_pool_test.json (test pool, lowercase key) ...")
    pool_test = load_evidence_pool(root / "Test SubTask 1" / "evidence_pool_test.json")
    print(f"  {len(pool_test)} evidence entries.")

    print("Loading a Subtask 1 test file (English) ...")
    test1_en = load_claims_only(root / "Test SubTask 1" / "subtask1_english_test.json")
    print(f"  {len(test1_en)} claims. First: {test1_en[0]}")

    print("Loading dev_subtask2.json ...")
    dev2 = load_claims_only(root / "SubTask 2" / "dev_subtask2.json")
    print(f"  {len(dev2)} claims.")

    print("Loading a Subtask 2 test file (Hindi) ...")
    test2_hi = load_claims_only(root / "Test SubTask 2" / "subtask2_hindi_test.json")
    print(f"  {len(test2_hi)} claims.")

    print("\nAll loads succeeded.")
