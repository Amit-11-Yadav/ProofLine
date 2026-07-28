"""
subtask2/retry_flagged.py — re-attempts retrieval for claims that were
previously flagged to a '<name>_needs_review.json' file (no evidence found
on the first pass).

This does NOT modify retrieval.py at all — it builds a broader search on
top of retrieval.py's existing public functions (search_web,
search_web_unrestricted, search_wikipedia, fetch_page_text,
deduplicate_passages), adding several things of its own:
  - a search restricted to Indian legal-news outlets (LiveLaw, Bar & Bench,
    SCC Online) — retrieval.py's DOMAIN_ALLOWLIST has no legal-specialist
    sources at all, which misses a large share of court-judgment-headline
    claims
  - a search restricted to international fact-check domains
  - the same searches retried with a shortened/denoised query
  - a hard wall-clock timeout wrapper around fetch_page_text(), because
    requests' own `timeout=` parameter does NOT bound DNS resolution time
  - a junk-URL filter: site-restricted searches sometimes return
    auto-generated sitemap/index pages (e.g.
    ".../staticsitemap/toi/news/2025-May-1") instead of real articles.
    These count as "results" but have no usable content, which was
    previously causing the pipeline to stop searching (treating a junk hit
    as success) instead of falling through to a tier that might have real
    evidence. They're now filtered out before deciding whether a tier
    "found" anything.
  - per-stage timing prints, so a slow claim shows exactly where the time
    went (search / fetch / wikipedia / summarizer) instead of one opaque
    total.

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
import concurrent.futures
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

LEGAL_NEWS_DOMAINS = {
    "english": [
        "livelaw.in",
        "barandbench.com",
        "scconline.com",
        "verdictum.in",
        "latestlaws.com"
    ],

    "hindi": [
        "hindi.livelaw.in",
        "jagran.com",
        "amarujala.com"
    ],

    "bengali": [
        "livelaw.in",
        "barandbench.com",
        "anandabazar.com"
    ],

    "codemix": [
        "livelaw.in",
        "barandbench.com",
        "scconline.com",
        "verdictum.in"
    ],
}

GLOBAL_FACTCHECK_DOMAINS = [
    "boomlive.in",
    "altnews.in",
    "newschecker.in",
    "factchecker.in",
    "vishvasnews.com",

    "factcheck.org",
    "snopes.com",
    "politifact.com",
    "fullfact.org",

    "reuters.com",
    "apnews.com",
    "afp.com"
]

_STOPWORDS = {
    "hai", "ho", "hoga", "hain", "the", "and", "for", "with", "that",
    "this", "aur", "kya", "koi", "hi", "ka", "ki", "ke", "ko", "se",
    "mein", "me", "par", "bhi", "to", "toh", "apne", "apna", "unka",
}

# NEW: URL patterns that are almost never real articles — auto-generated
# sitemap/index/tag/category listing pages. Matching one of these means
# the URL is filtered out of the result list entirely, BEFORE deciding
# whether a search tier "found" anything — so a page of junk no longer
# blocks fallback to a better tier.
_JUNK_URL_PATTERNS = [
    "/staticsitemap/", "/sitemap/", "/sitemap.xml", "/sitemap-",
    "/tag/", "/tags/", "/topic/", "/topics/", "/category/", "/categories/",
    "/archives/", "/archive/",
]


def _is_junk_url(url: str) -> bool:
    lowered = url.lower()
    return any(pattern in lowered for pattern in _JUNK_URL_PATTERNS)


def _filter_junk(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    kept = [r for r in results if not _is_junk_url(r.get("url", ""))]
    dropped = len(results) - len(kept)
    if dropped:
        print(f"    [filter] dropped {dropped} sitemap/index junk URL(s) from this tier's results")
    return kept


# One shared thread pool for hardened fetches, reused across the whole run
# instead of spinning up a new one per URL.
_FETCH_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4)
FETCH_WALL_CLOCK_TIMEOUT = 10  # seconds — hard cap regardless of what's hanging


def fetch_page_text_hardened(url: str) -> Optional[str]:
    """Wraps retrieval.py's fetch_page_text() with a hard wall-clock timeout.
    requests' own timeout= parameter does NOT cover DNS resolution — only
    time after a connection is established. Running the call in a worker
    thread and enforcing our own timeout on future.result() guarantees this
    returns within FETCH_WALL_CLOCK_TIMEOUT seconds no matter what's hanging
    underneath (DNS, connect, read, redirects, everything)."""
    if not url:
        return None
    future = _FETCH_EXECUTOR.submit(fetch_page_text, url)
    try:
        return future.result(timeout=FETCH_WALL_CLOCK_TIMEOUT)
    except concurrent.futures.TimeoutError:
        print(f"    [fetch] {url[:70]} did not respond within "
              f"{FETCH_WALL_CLOCK_TIMEOUT}s (likely slow DNS) — skipping")
        return None


def simplify_query(claim_text: str, max_words: int = 12) -> str:
    tokens = re.findall(r"[\w']+", claim_text, flags=re.UNICODE)
    kept = [t for t in tokens if t.lower() not in _STOPWORDS]
    if not kept:
        kept = tokens
    return " ".join(kept[:max_words])


def _serper_site_search(query: str, domains: List[str], num_results: int = 6) -> List[Dict[str, Any]]:
    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "SERPER_API_KEY environment variable not set."
        )

    headers = {
        "X-API-KEY": api_key,
        "Content-Type": "application/json"
    }

    # Google ignores very long OR queries.
    # Search 8 domains at a time and merge the results.
    BATCH_SIZE = 8

    all_results = []
    seen = set()

    for i in range(0, len(domains), BATCH_SIZE):

        batch = domains[i:i + BATCH_SIZE]

        site_filter = " OR ".join(f"site:{d}" for d in batch)
        full_query = f"{query} ({site_filter})"

        try:
            resp = requests.post(
                SERPER_URL,
                headers=headers,
                json={
                    "q": full_query,
                    "num": num_results
                },
                timeout=20,
            )

            resp.raise_for_status()

            data = resp.json()

            for item in data.get("organic", []):

                url = item.get("link", "")

                if not url or url in seen:
                    continue

                seen.add(url)

                all_results.append({
                    "url": url,
                    "title": item.get("title", ""),
                    "snippet": item.get("snippet", "")
                })

        except Exception as e:
            print(f"[warn] search batch failed: {e}")

    return all_results[:num_results]


def search_web_legal_news(query: str, language: str = "english", num_results: int = 6) -> List[Dict[str, Any]]:
    domains = LEGAL_NEWS_DOMAINS.get(language, [])
    if not domains:
        return []
    return _serper_site_search(query, domains, num_results=num_results)


def search_web_global_factcheck(query: str, num_results: int = 6) -> List[Dict[str, Any]]:
    return _serper_site_search(query, GLOBAL_FACTCHECK_DOMAINS, num_results=num_results)


def _passages_from_results(web_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    passages = []
    for item in web_results:
        text = fetch_page_text_hardened(item.get("url", ""))
        if not text:
            text = item.get("snippet", "")
        if text:
            passages.append({
                "url": item.get("url", ""),
                "title": item.get("title", ""),
                "text": text,
            })
    return passages


def _search_all_tiers(query: str, language: str, num_results: int = 6) -> List[Dict[str, Any]]:
    """Runs one query through every search tier in order, stopping at the
    first one that returns USABLE (non-junk) results: language allowlist ->
    legal-news -> unrestricted -> global fact-check. Junk sitemap/index
    hits are filtered out of each tier's results before checking whether
    that tier "found" anything — a tier that only turned up junk no longer
    blocks falling through to the next one."""
    for search_fn in (
        lambda: search_web(query, language=language, num_results=num_results),
        lambda: search_web_legal_news(query, language=language, num_results=num_results),
        lambda: search_web_unrestricted(query, num_results=num_results),
        lambda: search_web_global_factcheck(query, num_results=num_results),
    ):
        results = _filter_junk(search_fn())
        if results:
            return results
    return []


def retrieve_evidence_broadened(claim_text: str, language: str = "english",
                                 max_passages: int = 4) -> List[Dict[str, Any]]:
    """The retry-only broadened search: language domains -> legal-news ->
    unrestricted -> global fact-check domains -> same four again with a
    simplified query -> Wikipedia."""
    t0 = time.monotonic()
    web_results = _search_all_tiers(claim_text, language)

    if not web_results:
        simplified = simplify_query(claim_text)
        if simplified and simplified.lower() != claim_text.strip().lower():
            web_results = _search_all_tiers(simplified, language)
    t_search = time.monotonic() - t0

    t0 = time.monotonic()
    passages = _passages_from_results(web_results)
    t_fetch = time.monotonic() - t0

    t0 = time.monotonic()
    wiki_hit = search_wikipedia(claim_text, language=language)
    if wiki_hit:
        passages.append(wiki_hit)
    elif language != "english":
        wiki_hit_en = search_wikipedia(claim_text, language="english")
        if wiki_hit_en:
            passages.append(wiki_hit_en)
    t_wiki = time.monotonic() - t0

    print(f"    [timing] search={t_search:.1f}s fetch={t_fetch:.1f}s "
          f"wiki={t_wiki:.1f}s ({len(passages)} passages before dedup)")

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

    flagged_full = _load_json_list(review_path)
    flagged = flagged_full[:limit] if limit else flagged_full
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
            raise
        except Exception as exc:
            print(f"[warn] retrieval failed for {claim_id}: {exc}")
            passages = []

        t_summarize_start = time.monotonic()
        print("\n========== PASSAGES ==========")
        for idx, p in enumerate(passages, 1):
            print(f"\nPassage {idx}")
            print("URL:", p.get("url", ""))
            print("Title:", p.get("title", ""))
            print("Text:", p.get("text", "")[:500])   # first 500 chars
            print("==============================\n")
        summary = summarize_evidence(claim_text, passages)
        print("\n==========================")
        print("CLAIM:", claim_text)
        print("SUMMARY:")
        print(summary)
        print("==========================\n")
        t_summarize = time.monotonic() - t_summarize_start
        print(f"    [timing] summarize={t_summarize:.1f}s")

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
    parser.add_argument("--output", required=True)
    parser.add_argument("--review_file", default=None)
    parser.add_argument("--language", default=None, choices=["english", "hindi", "bengali", "codemix"])
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    retry_flagged(
        args.output, review_path=args.review_file,
        language=args.language, sleep_between=args.sleep, limit=args.limit,
    )