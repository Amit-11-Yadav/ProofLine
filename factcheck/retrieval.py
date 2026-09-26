
"""Live web evidence retrieval for the claim verifier.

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
import concurrent.futures
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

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

# Load once when retrieval.py is imported
_LOCAL_RERANK_MODEL = REPO_ROOT / "models" / "retriever"
RERANK_MODEL_PATH = os.environ.get(
    "FACTCHECK_RERANK_MODEL",
    str(_LOCAL_RERANK_MODEL) if _LOCAL_RERANK_MODEL.exists() else "sentence-transformers/LaBSE",
)
RERANK_MODEL = None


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

        # Sports / event reporting
        "sports.ndtv.com",
        "thebridge.in",
        "olympics.com",
        "espn.in",
        "sportstar.thehindu.com",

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

def rerank_passages(claim, passages, top_k=4, include_below_threshold=False):

    if not passages:
        return []

    model = get_embedder()

    texts = [
        p.get("title", "") + "\n" + p.get("text", "")[:1200]
        for p in passages
    ]

    embeddings = model.encode(
        [claim, *texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    claim_emb = embeddings[0]
    passage_emb = embeddings[1:]

    scores = passage_emb @ claim_emb

    ranked = sorted(
        zip(scores.tolist(), passages),
        key=lambda x: x[0],
        reverse=True,
    )

    if include_below_threshold:
        return [
            {**passage, "_relevance_score": float(score)}
            for score, passage in ranked[:top_k]
        ]

    filtered = [p for score, p in ranked if score >= MIN_SIMILARITY]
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

    # Prefer the original claim and a denoised keyword query. A punctuation
    # cleanup that produces the same text must not consume the second slot.
    if len(final_queries) > 1 and final_queries[1].lower() == claim.lower():
        final_queries.pop(1)
    return final_queries[:2]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _canonical_url(url: str) -> str:
    parsed = urlsplit(url.strip())
    if not parsed.netloc:
        return url.strip().rstrip("/")

    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    query = urlencode(
        sorted(
            (key, value)
            for key, value in parse_qsl(parsed.query, keep_blank_values=True)
            if not key.lower().startswith("utm_")
            and key.lower() not in {"fbclid", "gclid"}
        )
    )
    path = parsed.path.rstrip("/") or "/"
    return urlunsplit((parsed.scheme.lower(), host, path, query, ""))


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
def search_web(
    query: str,
    language: str = "english",
    num_results: int = 6,
    expand_queries: bool = True,
) -> List[Dict[str, Any]]:
    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "SERPER_API_KEY environment variable not set. "
            "Get a free key at https://serper.dev"
        )

    domains = DOMAIN_ALLOWLIST.get(language, DOMAIN_ALLOWLIST["english"])

    # Generate multiple search queries
    queries = generate_queries(query) if expand_queries else [query]

    seen_urls = set()
    all_results = []

    for q in queries:

        # Split domains into bounded batches so one claim cannot fan out into
        # dozens of paid requests.
        batch_size = 12
        max_batches = 3

        for batch_number, i in enumerate(range(0, len(domains), batch_size)):
            if batch_number >= max_batches:
                break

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
    try:
        resp.raise_for_status()
    except requests.HTTPError as exc:
        if resp.status_code in (401, 403):
            raise RuntimeError(
                "Serper rejected the request (HTTP 403/401). Check that "
                "SERPER_API_KEY is valid, active, and has remaining quota."
            ) from exc
        raise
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
def fetch_page_text(url: str, timeout: int = 4) -> Optional[str]:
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
def get_embedder() -> SentenceTransformer:
    global RERANK_MODEL
    if RERANK_MODEL is None:
        RERANK_MODEL = SentenceTransformer(str(RERANK_MODEL_PATH))
    return RERANK_MODEL


def deduplicate_passages(passages: List[Dict[str, Any]], threshold: float = 0.92) -> List[Dict[str, Any]]:
    if not passages:
        return []
    valid = []
    seen_urls = set()
    seen_texts = set()
    for passage in passages:
        text = str(passage.get("text", "")).strip()
        normalized_text = normalize_text(text)
        if not normalized_text:
            continue

        url = str(passage.get("url", "")).strip()
        canonical_url = _canonical_url(url) if url else ""
        if canonical_url and canonical_url in seen_urls:
            continue
        if normalized_text in seen_texts:
            continue

        if canonical_url:
            seen_urls.add(canonical_url)
        seen_texts.add(normalized_text)
        valid.append((passage, text))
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
    timings_ms: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:

    passages: List[Dict[str, Any]] = []
    seen_urls = set()
    queries = generate_queries(claim_text)

    def search_query(query):
        web_results = search_web(
            query,
            language=language,
            num_results=5,
            expand_queries=False,
        )
        if not web_results:
            web_results = search_web_unrestricted(
                query,
                num_results=5,
            )
        return web_results

    # Query variants and Wikipedia are independent network requests. Overlap
    # them so a slow source does not add its full latency to the others.
    stage_started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(queries) + 1) as executor:
        search_futures = [executor.submit(search_query, query) for query in queries]
        wiki_future = executor.submit(
            search_wikipedia, queries[-1], language=language
        )
        web_results = [
            item
            for future in search_futures
            for item in future.result()
        ]
        wiki = wiki_future.result()
    if timings_ms is not None:
        timings_ms["search"] = round((time.perf_counter() - stage_started) * 1000, 1)
        timings_ms["search_results"] = len(web_results) + int(wiki is not None)

    candidates = []
    for item in web_results:
        url = item.get("url", "")
        canonical_url = _canonical_url(url) if url else ""
        if canonical_url and canonical_url not in seen_urls:
            seen_urls.add(canonical_url)
            candidates.append(item)

    def fetch_candidate(item):
        text = fetch_page_text(item.get("url", "")) or item.get("snippet", "")
        if not text:
            return None
        return {
            "url": item.get("url", ""),
            "title": item.get("title", ""),
            "text": text,
        }

    stage_started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        passages.extend(
            item for item in executor.map(fetch_candidate, candidates) if item
        )
    if timings_ms is not None:
        timings_ms["page_fetch"] = round((time.perf_counter() - stage_started) * 1000, 1)
        timings_ms["fetched_passages"] = len(passages)

    if wiki:
        passages.append(wiki)

    stage_started = time.perf_counter()
    deduped = deduplicate_passages(
        passages,
        threshold=0.92,
    )

    ranked = rerank_passages(
        claim_text,
        deduped,
        top_k=max_passages,
        include_below_threshold=True,
    )
    if timings_ms is not None:
        timings_ms["embeddings_and_rank"] = round(
            (time.perf_counter() - stage_started) * 1000, 1
        )
        timings_ms["ranked_passages"] = len(ranked)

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
