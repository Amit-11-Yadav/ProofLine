"""
subtask2/retry_flagged.py — re-attempts retrieval for claims that were
previously flagged to a '<name>_needs_review.json' file (no evidence found
on the first pass).

This does NOT modify retrieval.py at all — it builds a broader search on
top of retrieval.py's existing public functions (search_web,
search_web_unrestricted, search_wikipedia, fetch_page_text,
deduplicate_passages), adding two more attempts of its own:
  - a search restricted to international fact-check domains
  - the same searches retried with a shortened/denoised query, for noisy
    or very long claim text that confuses search engines

Does NOT touch claims that already have a real prediction in the main
submission file — only processes what's in the review file. Claims that
get real evidence this time move into the main submission; claims that
still come up empty stay in the review file.

Usage (run from the repo root, once per language):
    python -m subtask2.retry_flagged ^
        --output subtask2/outputs/Codemix_subtask2.json ^
        --language codemix

This reads subtask2/outputs/Codemix_subtask2_needs_review.json
automatically (same naming convention as generate_submission.py) unless
--review_file is given explicitly.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from subtask2.retrieval import (
    search_web, search_web_unrestricted, search_wikipedia, fetch_page_text,
    deduplicate_passages, write_submission, write_review_flags, detect_language,
    SERPER_URL,
)
from subtask2.summarize import summarize_evidence, justify_prediction, has_sufficient_evidence
from subtask2.classify import VeracityClassifier


# ---------------------------------------------------------------------------
# Extra search tiers, local to this script — retrieval.py is untouched.
# ---------------------------------------------------------------------------
GLOBAL_FACTCHECK_DOMAINS = [
    "factcheck.org", "snopes.com", "politifact.com",
    "reuters.com", "apnews.com", "afp.com", "fullfact.org",
]

_STOPWORDS = {
    "hai", "ho", "hoga", "hain", "the", "and", "for", "with", "that",
    "this", "aur", "kya", "koi", "hi", "ka", "ki", "ke", "ko", "se",
    "mein", "me", "par", "bhi", "to", "toh", "apne", "apna", "unka",
}


def simplify_query(claim_text: str, max_words: int = 12) -> str:
    """Shorter, denoised query for the simplified-query retry tier. Long
    social-media posts (especially code-mixed ones) often confuse search
    engines more than they help — keeps only the first max_words
    non-stopword tokens, which tends to preserve names/entities/keywords
    while dropping filler."""
    tokens = re.findall(r"[\w']+", claim_text, flags=re.UNICODE)
    kept = [t for t in tokens if t.lower() not in _STOPWORDS]
    if not kept:
        kept = tokens
    return " ".join(kept[:max_words])


def search_web_global_factcheck(query: str, num_results: int = 6) -> List[Dict[str, Any]]:
    """International fact-check outlets — same request shape as
    retrieval.py's search_web()/search_web_unrestricted(), just with a
    different domain filter, built here instead of in retrieval.py."""
    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "SERPER_API_KEY environment variable not set. Get a free key at "
            "https://serper.dev and run (Windows cmd): set SERPER_API_KEY=your_key_here"
        )
    site_filter = " OR ".join(f"site:{d}" for d in GLOBAL_FACTCHECK_DOMAINS)
    full_query = f"{query} ({site_filter})"

    resp = requests.post(
        SERPER_URL,
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": full_query, "num": num_results},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()

    return [
        {"url": item.get("link", ""), "title": item.get("title", ""), "snippet": item.get("snippet", "")}
        for item in data.get("organic", [])[:num_results]
    ]


def _passages_from_results(web_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    passages = []
    for item in web_results:
        text = fetch_page_text(item.get("url", ""))
        if not text:
            text = item.get("snippet", "")
        if text:
            passages.append({
                "url": item.get("url", ""),
                "title": item.get("title", ""),
                "text": text,
            })
    return passages


def retrieve_evidence_broadened(claim_text: str, language: str = "english",
                                 max_passages: int = 4) -> List[Dict[str, Any]]:
    """The retry-only broadened search: language domains -> unrestricted ->
    global fact-check domains -> same three again with a simplified query
    -> Wikipedia. Everything except the last two tiers and the simplified
    pass reuses retrieval.py's own functions directly."""
    web_results = search_web(claim_text, language=language, num_results=6)
    if not web_results:
        web_results = search_web_unrestricted(claim_text, num_results=6)
    if not web_results:
        web_results = search_web_global_factcheck(claim_text, num_results=6)

    if not web_results:
        simplified = simplify_query(claim_text)
        if simplified and simplified.lower() != claim_text.strip().lower():
            web_results = search_web(simplified, language=language, num_results=6)
            if not web_results:
                web_results = search_web_unrestricted(simplified, num_results=6)
            if not web_results:
                web_results = search_web_global_factcheck(simplified, num_results=6)

    passages = _passages_from_results(web_results)

    wiki_hit = search_wikipedia(claim_text, language=language)
    if wiki_hit:
        passages.append(wiki_hit)
    elif language != "english":
        # retrieval.py's search_wikipedia() only checks the language-specific
        # wiki; try English Wikipedia too since international topics often
        # aren't covered on smaller-language Wikipedias at all.
        wiki_hit_en = search_wikipedia(claim_text, language="english")
        if wiki_hit_en:
            passages.append(wiki_hit_en)

    deduped = deduplicate_passages(passages, threshold=0.92)
    return deduped[:max_passages]


# ---------------------------------------------------------------------------
# Retry orchestration
# ---------------------------------------------------------------------------
def _review_path_for(output_path: str) -> str:
    return str(Path(output_path).with_name(Path(output_path).stem + "_needs_review.json"))


def _load_json_list(path: str):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _format_hms(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def retry_flagged(output_path: str, review_path: str = None, language: str = None,
                   sleep_between: float = 0.5, limit: int = None):
    review_path = review_path or _review_path_for(output_path)

    # Load the FULL review file before any --limit slicing. write_review_flags()
    # overwrites review_path wholesale, so anything not accounted for here would
    # otherwise be silently destroyed the moment this run writes its first update
    # (this is exactly what happened previously: a --limit run wiped out every
    # flagged claim beyond the limit, because only the limited subset was ever
    # tracked in memory).
    flagged_full = _load_json_list(review_path)
    flagged = flagged_full[:limit] if limit else flagged_full
    # Entries present in the full file but excluded by --limit this run — these
    # must be carried through to every write_review_flags() call untouched.
    untouched_beyond_limit = flagged_full[len(flagged):] if limit else []

    if not flagged:
        print(f"No flagged claims found in {review_path} — nothing to retry.")
        return

    main_records = {rec["ID"]: rec for rec in _load_json_list(output_path)}
    to_retry = [f for f in flagged if f["ID"] not in main_records]
    already_resolved = len(flagged) - len(to_retry)
    if already_resolved:
        print(f"[skip] {already_resolved} flagged IDs already have a real "
              f"prediction in {output_path} — leaving those as-is.")

    print(f"Retrying {len(to_retry)} flagged claims from {review_path} "
          f"with broadened retrieval (retrieval.py itself is unchanged)...")
    if untouched_beyond_limit:
        print(f"[limit] {len(untouched_beyond_limit)} additional flagged claims "
              f"exist beyond --limit {limit} — they will be preserved in "
              f"{review_path} untouched, not retried this run.")

    classifier = VeracityClassifier()
    still_flagged = []
    resolved_count = 0
    run_start = time.monotonic()

    for i, entry in enumerate(to_retry):
        claim_id = entry["ID"]
        claim_text = entry.get("Text", "")
        lang = language or detect_language(claim_id)

        claim_start = time.monotonic()
        try:
            passages = retrieve_evidence_broadened(claim_text, language=lang)
        except RuntimeError:
            raise  # missing API key — fail loudly
        except Exception as exc:
            print(f"[warn] retrieval failed for {claim_id}: {exc}")
            passages = []

        summary = summarize_evidence(claim_text, passages)
        claim_duration = time.monotonic() - claim_start
        elapsed = time.monotonic() - run_start

        if not has_sufficient_evidence(summary):
            still_flagged.append({
                "ID": claim_id,
                "Text": claim_text,
                "Reason": "no_evidence_retrieved",
            })
            print(f"[{i + 1}/{len(to_retry)}] {claim_id} -> still no evidence "
                  f"| {claim_duration:.1f}s | elapsed {_format_hms(elapsed)}")
        else:
            label, confidence = classifier.predict(claim_text, summary)
            justification = justify_prediction(claim_text, summary, label)
            main_records[claim_id] = {
                "ID": claim_id,
                "Evidence": summary,
                "Prediction": label,
                "Justification": justification,
            }
            resolved_count += 1
            print(f"[{i + 1}/{len(to_retry)}] {claim_id} -> RESOLVED: {label} "
                  f"| {claim_duration:.1f}s | elapsed {_format_hms(elapsed)}")

        write_submission(output_path, list(main_records.values()))
        write_review_flags(output_path, still_flagged + untouched_beyond_limit)

        time.sleep(sleep_between)

    total_elapsed = time.monotonic() - run_start
    total_remaining = len(still_flagged) + len(untouched_beyond_limit)
    print(f"\nDone in {_format_hms(total_elapsed)}: {resolved_count} claims resolved "
          f"and moved into {output_path}, {total_remaining} still have no "
          f"retrievable evidence and remain in {review_path} "
          f"({len(still_flagged)} retried and failed again"
          + (f", {len(untouched_beyond_limit)} not yet retried due to --limit" if untouched_beyond_limit else "")
          + ").")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True,
                         help="Main submission file (e.g. subtask2/outputs/Codemix_subtask2.json). "
                              "The matching _needs_review.json is read/written automatically.")
    parser.add_argument("--review_file", default=None,
                         help="Override the auto-derived needs_review file path.")
    parser.add_argument("--language", default=None, choices=["english", "hindi", "bengali", "codemix"])
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None,
                         help="Only retry the first N flagged claims (for testing).")
    args = parser.parse_args()

    retry_flagged(
        args.output, review_path=args.review_file,
        language=args.language, sleep_between=args.sleep, limit=args.limit,
    )
