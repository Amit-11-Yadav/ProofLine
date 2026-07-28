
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
from sentence_transformers import SentenceTransformer, util

try:
    import trafilatura
except ImportError:
    trafilatura = None

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load once when retrieval.py is imported
RERANK_MODEL = SentenceTransformer("sentence-transformers/LaBSE")


# ---------------------------------------------------------------------------
# Domain allow-lists (Step 7.2 of the plan) — adjust freely per your judgment
# of which fact-check / news sources you trust for each language.
# ---------------------------------------------------------------------------
DOMAIN_ALLOWLIST = {
    "english": [
        # Fact Check
        "boomlive.in",
        "altnews.in",
        "newschecker.in",
        "factchecker.in",
        "vishvasnews.com",

        # Government / Official
        "pib.gov.in",
        "eci.gov.in",
        "mohfw.gov.in",
        "who.int",
        "mygov.in",
        "india.gov.in",
        "uidai.gov.in",
        "supremecourt.gov.in",

        # National Newspapers
        "thehindu.com",
        "indianexpress.com",
        "hindustantimes.com",
        "timesofindia.indiatimes.com",
        "deccanherald.com",
        "telegraphindia.com",
        "theprint.in",
        "livemint.com",
        "business-standard.com",
        "financialexpress.com",
        "economictimes.indiatimes.com",

        # Wire Services
        "reuters.com",
        "apnews.com",
        "afp.com",
        "pti.in",
        "aninews.in",

        # TV News
        "ndtv.com",
        "indiatoday.in",
        "news18.com",
        "cnnnews18.com",
        "timesnownews.com",
        "republicworld.com",
        "wionews.com",
        "tv9bharatvarsh.com",
        "zeenews.india.com",

        # Legal
        "livelaw.in",
        "barandbench.com",
        "scconline.com"
    ],

    "hindi": [
        "aajtak.in",
        "abplive.com",
        "tv9hindi.com",
        "jagran.com",
        "amarujala.com",
        "bhaskar.com",
        "livehindustan.com",
        "patrika.com",
        "navbharattimes.indiatimes.com",
        "zeenews.india.com",
        "news18.com",
        "ndtv.in",

        "boomlive.in",
        "altnews.in",
        "newschecker.in",
        "vishvasnews.com",

        "pib.gov.in",
        "eci.gov.in",
        "mohfw.gov.in",

        "hindi.livelaw.in"
    ],

    "bengali": [
        "anandabazar.com",
        "bartamanpatrika.com",
        "eisamay.com",
        "sangbadpratidin.in",
        "tv9bangla.com",
        "abpananda.abplive.in",
        "news18.com",

        "boomlive.in",
        "altnews.in",
        "newschecker.in",

        "pib.gov.in",
        "eci.gov.in"
    ],

    "codemix": [
        "boomlive.in",
        "altnews.in",
        "newschecker.in",
        "vishvasnews.com",

        "thehindu.com",
        "indianexpress.com",
        "hindustantimes.com",
        "timesofindia.indiatimes.com",
        "deccanherald.com",

        "ndtv.com",
        "indiatoday.in",
        "news18.com",
        "cnnnews18.com",
        "timesnownews.com",
        "republicworld.com",
        "wionews.com",

        "aajtak.in",
        "abplive.com",
        "tv9hindi.com",
        "jagran.com",
        "amarujala.com",
        "bhaskar.com",
        "livehindustan.com",

        "reuters.com",
        "apnews.com",
        "afp.com",
        "pti.in",
        "aninews.in",

        "pib.gov.in",
        "eci.gov.in",
        "mohfw.gov.in",
        "who.int",

        "livelaw.in",
        "barandbench.com"
    ],
}

WIKI_API = {
    "english": "https://en.wikipedia.org/w/api.php",
    "hindi": "https://hi.wikipedia.org/w/api.php",
    "bengali": "https://bn.wikipedia.org/w/api.php",
    "codemix": "https://en.wikipedia.org/w/api.php",
}

SERPER_URL = "https://google.serper.dev/search"

STOPWORDS = {
    "hai","hain","tha","thi","the","ko","ki","ke","ka","aur","or","par","se",
    "me","mai","main","ye","yeh","wo","woh","to","tu","tum","hum","ham","apne",
    "apna","apni","apko","sir","ji","bhai","k","kr","kar","bhi","hi","nahi",
    "nahi","ab","fir","phir","iska","iske","inki","unka","unki","uska","uski",
    "is","are","was","were","be","a","an","the","of","for","and","in","on"
}

MIN_SIMILARITY = 0.45

def rerank_passages(claim, passages, top_k=4):

    if not passages:
        return []

    texts = [
        p.get("title", "") + "\n" + p.get("text", "")[:1200]
        for p in passages
    ]

    claim_emb = RERANK_MODEL.encode(
        claim,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    passage_emb = RERANK_MODEL.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    scores = passage_emb @ claim_emb

    ranked = sorted(
        zip(scores.tolist(), passages),
        key=lambda x: x[0],
        reverse=True,
    )

    filtered = [
        p
        for score, p in ranked
        if score >= MIN_SIMILARITY
    ]

    return filtered[:top_k]

def generate_queries(claim: str):
    """
    Produce multiple search queries from one noisy claim.
    Returns 4-6 progressively broader queries.
    """

    claim = claim.strip()

    queries = []

    # 1. Original claim
    queries.append(claim)

    # 2. Clean punctuation
    cleaned = re.sub(r"[^A-Za-z0-9\u0900-\u097F ]+", " ", claim)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if cleaned != claim:
        queries.append(cleaned)

    # 3. Keyword query
    words = cleaned.split()

    keywords = [
        w for w in words
        if len(w) > 2 and w.lower() not in STOPWORDS
    ]

    if keywords:
        queries.append(" ".join(keywords[:8]))

    # 4. Named entities (capitalized OR long words)
    entities = []

    for w in words:
        if (
            w[:1].isupper()
            or len(w) >= 6
        ):
            entities.append(w)

    if len(entities) >= 2:
        queries.append(" ".join(entities[:5]))

    # Remove duplicates
    seen = set()
    final_queries = []

    for q in queries:
        q = q.strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            final_queries.append(q)

    return final_queries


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
            "SERPER_API_KEY environment variable not set. "
            "Get a free key at https://serper.dev"
        )

    domains = DOMAIN_ALLOWLIST.get(language, DOMAIN_ALLOWLIST["english"])

    # Generate multiple search queries
    queries = generate_queries(query)

    seen_urls = set()
    all_results = []

    for q in queries:

        # Split domains into batches so the Google query doesn't become too long
        batch_size = 8

        for i in range(0, len(domains), batch_size):

            batch = domains[i:i + batch_size]

            site_filter = " OR ".join(f"site:{d}" for d in batch)

            full_query = f"{q} ({site_filter})"

            try:
                resp = requests.post(
                    SERPER_URL,
                    headers={
                        "X-API-KEY": api_key,
                        "Content-Type": "application/json",
                    },
                    json={
                        "q": full_query,
                        "num": min(6, num_results),
                    },
                    timeout=20,
                )

                resp.raise_for_status()

                data = resp.json()

                for item in data.get("organic", []):

                    url = item.get("link", "")

                    if not url or url in seen_urls:
                        continue

                    seen_urls.add(url)

                    # Filter obvious junk
                    lower = url.lower()

                    if any(x in lower for x in [
                        "youtube.com",
                        "youtu.be",
                        "instagram.com",
                        "facebook.com",
                        "/archives",
                        "archive",
                        "appstore",
                        "play.google",
                        "itunes",
                        "apps.apple",
                    ]):
                        continue

                    all_results.append({
                        "url": url,
                        "title": item.get("title", ""),
                        "snippet": item.get("snippet", ""),
                    })

            except requests.RequestException:
                continue

            # Enough evidence collected
            if len(all_results) >= num_results:
                return all_results[:num_results]

    return all_results[:num_results]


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
def retrieve_evidence(
    claim_text: str,
    language: str = "english",
    max_passages: int = 4,
) -> List[Dict[str, Any]]:

    passages: List[Dict[str, Any]] = []

    seen_urls = set()

    # Generate multiple search queries
    queries = generate_queries(claim_text)

    for q in queries:

        web_results = search_web(
            q,
            language=language,
            num_results=4,
        )

        if not web_results:
            web_results = search_web_unrestricted(
                q,
                num_results=4,
            )

        for item in web_results:

            url = item.get("url", "")

            if not url or url in seen_urls:
                continue

            seen_urls.add(url)

            text = fetch_page_text(url)

            if not text:
                text = item.get("snippet", "")

            if not text:
                continue

            passages.append({
                "url": url,
                "title": item.get("title", ""),
                "text": text,
            })

        # Stop once we've collected enough passages
        if len(passages) >= max_passages * 3:
            break

    # Wikipedia using the cleanest query
    wiki = search_wikipedia(
        queries[-1],
        language=language,
    )

    if wiki:
        passages.append(wiki)

    deduped = deduplicate_passages(
    passages,
    threshold=0.92,
    )

    ranked = rerank_passages(
        claim_text,
        deduped,
        top_k=max_passages,
    )

    return ranked


# ---------------------------------------------------------------------------
# Shared I/O helpers (same shape as the old draft, kept for compatibility)
# ---------------------------------------------------------------------------
def load_claims(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _atomic_write_json(path: str, data: List[Dict[str, Any]]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    os.replace(temp_path, path)
    return str(path)


def write_submission(path: str, records: List[Dict[str, Any]]):
    return _atomic_write_json(path, records)


def write_review_flags(path: str, flagged: List[Dict[str, Any]]):
    """Writes claims that had no retrievable evidence to a companion
    '<name>_needs_review.json' file next to the main submission, so they're
    never silently classified/justified and never silently dropped either —
    they need a human to go find evidence (or confirm none exists) before
    they can get a real SUPPORTS/REFUTES label.

    The write is atomic, so a crash while the file is being written cannot
    leave the review file blank or truncated."""
    review_path = Path(path).with_name(Path(path).stem + "_needs_review.json")
    return _atomic_write_json(review_path, flagged)
