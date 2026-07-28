"""
diagnose_missing.py — figures out WHICH stage is killing evidence retrieval
for your flagged/missing claims, instead of guessing.

For each claim it prints, stage by stage:
  1. how many results the domain-restricted search returned
  2. how many results the unrestricted fallback search returned (only if #1 was 0)
  3. whether Wikipedia returned a hit
  4. how many passages survived fetch+dedup (i.e. what summarize_evidence() actually sees)
  5. what the Ollama summarizer said, and whether has_sufficient_evidence()
     accepted it

Run from the repo root, after rebuild_review_files.py has produced the
*_needs_review.json file for the language you're checking:

    python diagnose_missing.py \
        --review_file subtask2/outputs/Bengali_subtask2_needs_review.json \
        --language bengali \
        --n 8

Read the printed stage for each claim:
  - "search: 0 results (both tiers)"      -> Serper problem (quota / key / query)
  - "search: N results -> 0 passages"      -> fetch_page_text problem (site blocking, trafilatura failing on all N)
  - "passages: N -> summarizer says NO_RELEVANT_EVIDENCE"  -> Ollama/summarizer being overly conservative, not a retrieval problem at all
  - "passages: N -> ConnectionError calling Ollama"        -> Ollama isn't running
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from subtask2.retrieval import (
    search_web, search_web_unrestricted, search_wikipedia,
    fetch_page_text, deduplicate_passages,
)
from subtask2.summarize import summarize_evidence, has_sufficient_evidence, NO_EVIDENCE_MARKER


def diagnose_one(claim_text: str, language: str):
    print(f"  claim: {claim_text[:100]!r}")

    try:
        allow_results = search_web(claim_text, language=language, num_results=6)
    except Exception as exc:
        print(f"    [FAIL] domain-restricted search errored: {exc}")
        return
    print(f"    domain-restricted search: {len(allow_results)} results")

    web_results = allow_results
    if not web_results:
        try:
            web_results = search_web_unrestricted(claim_text, num_results=6)
        except Exception as exc:
            print(f"    [FAIL] unrestricted search errored: {exc}")
            return
        print(f"    unrestricted fallback search: {len(web_results)} results")

    passages = []
    if not web_results:
        print("    -> STAGE 1 FAILURE: search returned 0 results on both tiers. "
              "This is a Serper quota/key/query problem, not a code logic problem.")
        # still check wikipedia below, since retrieve_evidence() does too
    else:
        for item in web_results:
            text = fetch_page_text(item.get("url", ""))
            source = "fetched page"
            if not text:
                text = item.get("snippet", "")
                source = "snippet fallback"
            if text:
                passages.append({"url": item.get("url", ""), "title": item.get("title", ""), "text": text})
                print(f"      + {source} ({len(text)} chars): {item.get('url', '')[:70]}")
            else:
                print(f"      - nothing usable (no page text, empty snippet): {item.get('url', '')[:70]}")

    wiki_hit = None
    try:
        wiki_hit = search_wikipedia(claim_text, language=language)
    except Exception as exc:
        print(f"    [warn] wikipedia lookup errored: {exc}")
    print(f"    wikipedia hit: {'yes' if wiki_hit else 'no'}")

    all_passages = passages
    if wiki_hit:
        all_passages = all_passages + [wiki_hit]

    if not all_passages:
        print("    -> STAGE 2 FAILURE: 0 usable passages reached the summarizer "
              "(search had hits but fetch+snippet both came up empty, or search truly had nothing).")
        return

    deduped = deduplicate_passages(all_passages, threshold=0.92)
    print(f"    passages after dedup: {len(deduped)} (from {len(all_passages)} raw)")

    try:
        summary = summarize_evidence(claim_text, deduped)
    except Exception as exc:
        print(f"    -> STAGE 3 FAILURE: summarize_evidence() raised: {exc}")
        print("       If this is a ConnectionError, Ollama is not running / not reachable.")
        return

    ok = has_sufficient_evidence(summary)
    print(f"    summarizer verdict: {'SUFFICIENT' if ok else 'INSUFFICIENT'}")
    print(f"    summary text: {summary[:200]!r}")
    if not ok:
        print("    -> STAGE 3 FAILURE: passages existed but the summarizer decided none were "
              "relevant. This means retrieval is fine — the fix belongs in summarize.py's "
              "prompt/threshold, not in retrieval.py.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review_file", required=True)
    parser.add_argument("--language", required=True,
                         choices=["english", "hindi", "bengali", "codemix"])
    parser.add_argument("--n", type=int, default=5, help="How many flagged claims to sample.")
    args = parser.parse_args()

    with open(args.review_file, "r", encoding="utf-8") as f:
        flagged = json.load(f)

    sample = flagged[:args.n]
    print(f"Diagnosing {len(sample)} of {len(flagged)} flagged claims from {args.review_file}\n")

    for i, entry in enumerate(sample):
        print(f"[{i + 1}/{len(sample)}] ID: {entry['ID']}")
        diagnose_one(entry.get("Text", ""), args.language)
        print()


if __name__ == "__main__":
    main()
