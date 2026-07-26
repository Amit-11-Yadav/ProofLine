
"""
subtask2/retrieval.py — Step 7 of the IndicClaimVer@FIRE-2026 plan.

Given a claim, retrieves real evidence passages from:
  1. A domain-restricted web search (Serper.dev by default)
  2. Wikipedia (language-appropriate)
then deduplicates near-identical passages using the fine-tuned LaBSE
embedding model from Step 4 (cosine similarity via the model itself,
not the word-overlap heuristic the previous draft used).

Environment variables required:
  SERPER_API_KEY   — free key from https://serper.dev

Swap search providers: replace the body of search_web() with a Bing/Google
CSE call — keep the same return shape (list of {"url","title","snippet"}).
"""

import os
import re
import sys
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

try:
    import trafilatura
except ImportError:
    trafilatura = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Domain allow-lists (Step 7.2 of the plan) — adjust freely per your judgment
# of which fact-check / news sources you trust for each language.
# ---------------------------------------------------------------------------
DOMAIN_ALLOWLIST = {
    "english": [
        "boomlive.in", "altnews.in", "pib.gov.in", "factchecker.in",
        "thehindu.com", "indianexpress.com", "ndtv.com",
        "timesofindia.indiatimes.com", "reuters.com", "pti.in",
    ],
    "hindi": [
        "boomlive.in", "altnews.in", "aajtak.in",
        "jagran.com", "bhaskar.com", "abplive.com",
        "navbharattimes.indiatimes.com",
    ],
    "bengali": [
        "anandabazar.com", "bartamanpatrika.com", "eisamay.com",
        "boomlive.in", "zeenews.india.com",
    ],
    "codemix": [
        "boomlive.in", "altnews.in", "aajtak.in", "ndtv.com",
        "indianexpress.com", "timesofindia.indiatimes.com",
    ],
}

WIKI_API = {
    "english": "https://en.wikipedia.org/w/api.php",
    "hindi": "https://hi.wikipedia.org/w/api.php",
    "bengali": "https://bn.wikipedia.org/w/api.php",
    "codemix": "https://en.wikipedia.org/w/api.php",
}

SERPER_URL = "https://google.serper.dev/search"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def detect_language(entry_id: str) -> str:
    """
    Best-effort language detection from the claim ID pattern, e.g.
    'S2/T/HI/1001' -> hindi. Falls back to english if the pattern doesn't
    match. Pass --language explicitly to generate_submission.py to skip
    this guess entirely (recommended).
    """
    upper_id = entry_id.upper()
    if "/HI/" in upper_id or "HINDI" in upper_id:
        return "hindi"
    if "/BN/" in upper_id or "BENGALI" in upper_id:
        return "bengali"
    if "/CM/" in upper_id or "CODEMIX" in upper_id:
        return "codemix"
    return "english"


# ---------------------------------------------------------------------------
# Step 7.2 — domain-restricted web search
# ---------------------------------------------------------------------------
def search_web(query: str, language: str = "english", num_results: int = 6) -> List[Dict[str, Any]]:
    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "SERPER_API_KEY environment variable not set. Get a free key at "
            "https://serper.dev and run (Windows cmd): set SERPER_API_KEY=your_key_here"
        )

    domains = DOMAIN_ALLOWLIST.get(language, DOMAIN_ALLOWLIST["english"])
    site_filter = " OR ".join(f"site:{d}" for d in domains)
    full_query = f"{query} ({site_filter})"

    resp = requests.post(
        SERPER_URL,
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": full_query, "num": num_results},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()

    results = []
    for item in data.get("organic", [])[:num_results]:
        results.append({
            "url": item.get("link", ""),
            "title": item.get("title", ""),
            "snippet": item.get("snippet", ""),
        })
    return results


def search_web_unrestricted(query: str, num_results: int = 6) -> List[Dict[str, Any]]:
    """Fallback for when the domain-restricted search in search_web() comes
    back empty. Same endpoint, no site: filter. This is a genuine second
    attempt at finding evidence — not a substitute for having any — so it's
    only ever called after the allow-listed search fails, and its results
    still have to survive dedup/relevance the same as anything else."""
    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "SERPER_API_KEY environment variable not set. Get a free key at "
            "https://serper.dev and run (Windows cmd): set SERPER_API_KEY=your_key_here"
        )

    resp = requests.post(
        SERPER_URL,
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": query, "num": num_results},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()

    results = []
    for item in data.get("organic", [])[:num_results]:
        results.append({
            "url": item.get("link", ""),
            "title": item.get("title", ""),
            "snippet": item.get("snippet", ""),
        })
    return results


# ---------------------------------------------------------------------------
# Step 7.3 — Wikipedia
# ---------------------------------------------------------------------------
def search_wikipedia(query: str, language: str = "english") -> Optional[Dict[str, Any]]:
    api_url = WIKI_API.get(language, WIKI_API["english"])
    try:
        search_resp = requests.get(api_url, params={
            "action": "query", "list": "search", "srsearch": query,
            "format": "json", "srlimit": 1,
        }, timeout=15)
        search_resp.raise_for_status()
        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return None
        title = hits[0]["title"]

        extract_resp = requests.get(api_url, params={
            "action": "query", "prop": "extracts", "exintro": True,
            "explaintext": True, "titles": title, "format": "json",
        }, timeout=15)
        extract_resp.raise_for_status()
        pages = extract_resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            extract = page.get("extract", "").strip()
            if extract:
                host = api_url.split("/")[2]
                return {
                    "url": f"https://{host}/wiki/{title.replace(' ', '_')}",
                    "title": title,
                    "text": extract,
                }
    except requests.RequestException:
        return None
    return None


# ---------------------------------------------------------------------------
# Step 7.4 — fetch full page text (falls back to the search snippet if the
# page can't be fetched/parsed, so one bad URL doesn't kill retrieval).
# Uses a hard timeout via requests instead of trafilatura.fetch_url(),
# whose default timeout handling is unreliable and can hang far longer
# than expected on a slow/dead site.
# ---------------------------------------------------------------------------
def fetch_page_text(url: str, timeout: int = 8) -> Optional[str]:
    if not url or trafilatura is None:
        return None
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0"},
            allow_redirects=True,
        )
        resp.raise_for_status()
    except requests.exceptions.RequestException:
        return None  # dead/slow site — skip it, don't hang the pipeline

    try:
        text = trafilatura.extract(resp.text, favor_precision=True)
        return text.strip() if text else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Step 7.5 — embedding-based deduplication, reusing the fine-tuned retriever
# from Step 4 (this replaces the word-overlap heuristic from the old draft).
# ---------------------------------------------------------------------------
_EMBEDDER = None


def get_embedder() -> SentenceTransformer:
    global _EMBEDDER
    if _EMBEDDER is None:
        model_path = REPO_ROOT / "subtask1" / "finetuned_labse_retriever"
        if not model_path.exists():
            model_path = "sentence-transformers/LaBSE"  # fallback to base model
        _EMBEDDER = SentenceTransformer(str(model_path))
    return _EMBEDDER


def deduplicate_passages(passages: List[Dict[str, Any]], threshold: float = 0.92) -> List[Dict[str, Any]]:
    if not passages:
        return []
    texts = [str(p.get("text", "")).strip() for p in passages]
    valid = [(p, t) for p, t in zip(passages, texts) if t]
    if not valid:
        return []

    embedder = get_embedder()
    vectors = embedder.encode(
        [t for _, t in valid], normalize_embeddings=True, convert_to_numpy=True
    )

    kept: List[Dict[str, Any]] = []
    kept_vectors: List[np.ndarray] = []
    for (passage, _text), vector in zip(valid, vectors):
        is_duplicate = False
        for kv in kept_vectors:
            similarity = float(np.dot(vector, kv))
            if similarity >= threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(passage)
            kept_vectors.append(vector)
    return kept


# ---------------------------------------------------------------------------
# Orchestration — Step 7 end-to-end for one claim
# ---------------------------------------------------------------------------
def retrieve_evidence(claim_text: str, language: str = "english", max_passages: int = 4) -> List[Dict[str, Any]]:
    # max_passages default reduced from 6 -> 4: fewer passages sent to
    # summarize.py means fewer input tokens per Groq call, which is what
    # was actually blowing past the free-tier TPM (tokens-per-minute) cap.
    passages: List[Dict[str, Any]] = []

    web_results = search_web(claim_text, language=language, num_results=6)
    if not web_results:
        # The allow-listed domains found nothing — try one broader,
        # unrestricted search before concluding there's no evidence at all.
        # Still subject to the same fetch/dedup treatment below, so a hit
        # here isn't treated any differently than a hit from search_web().
        web_results = search_web_unrestricted(claim_text, num_results=6)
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

    wiki_hit = search_wikipedia(claim_text, language=language)
    if wiki_hit:
        passages.append(wiki_hit)

    deduped = deduplicate_passages(passages, threshold=0.92)
    return deduped[:max_passages]


# ---------------------------------------------------------------------------
# Shared I/O helpers (same shape as the old draft, kept for compatibility)
# ---------------------------------------------------------------------------
def load_claims(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_submission(path: str, records: List[Dict[str, Any]]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)


def write_review_flags(path: str, flagged: List[Dict[str, Any]]):
    """Writes claims that had no retrievable evidence to a companion
    '<name>_needs_review.json' file next to the main submission, so they're
    never silently classified/justified and never silently dropped either —
    they need a human to go find evidence (or confirm none exists) before
    they can get a real SUPPORTED/REFUTED label."""
    review_path = str(Path(path).with_name(Path(path).stem + "_needs_review.json"))
    Path(review_path).parent.mkdir(parents=True, exist_ok=True)
    with open(review_path, "w", encoding="utf-8") as handle:
        json.dump(flagged, handle, ensure_ascii=False, indent=2)
    return review_path
