"""
subtask2/summarize.py — Steps 8 & 9 of the plan: LLM-based evidence
summarization and justification, via Groq's free API.

Environment variable required:
  GROQ_API_KEY — free key from https://console.groq.com

Note: Groq occasionally renames/retires model IDs. If GROQ_MODEL below
returns a 400/404 "model not found" error, check https://console.groq.com/docs/models
for the current Llama 4 Scout model string and update the constant.
"""

import os
import time
from typing import List, Dict, Any

import requests

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"  # Llama 4 Scout was deprecated by Groq on 2026-06-17

# Passage truncation length in characters, kept short to stay under the
# free-tier TPM (tokens-per-minute) cap — this was the actual bottleneck,
# not the request-count limit. ~700 chars is roughly 150-200 tokens per
# passage, vs. the previous 1500 chars (~350-400 tokens).
PASSAGE_CHAR_LIMIT = 700


def _call_groq(prompt: str, max_tokens: int = 300, temperature: float = 0.2,
               max_retries: int = 6) -> str:
    """Calls Groq's chat completions endpoint, retrying on 429 (rate limit)
    and 5xx (transient server errors) instead of dying immediately."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY environment variable not set. Get a free key at "
            "https://console.groq.com and run (Windows cmd): set GROQ_API_KEY=your_key_here"
        )

    last_exc = None
    for attempt in range(max_retries):
        resp = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=30,
        )

        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after else min(2 ** attempt * 2, 60)
            print(f"[groq] 429 rate limited, waiting {wait_s:.0f}s (attempt {attempt + 1}/{max_retries})")
            time.sleep(wait_s)
            last_exc = requests.exceptions.HTTPError(f"429 after {attempt + 1} attempts", response=resp)
            continue

        try:
            resp.raise_for_status()
        except requests.exceptions.HTTPError:
            if resp.status_code >= 500:
                wait_s = min(2 ** attempt, 30)
                print(f"[groq] {resp.status_code} server error, waiting {wait_s:.0f}s "
                      f"(attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_s)
                last_exc = requests.exceptions.HTTPError(f"{resp.status_code} server error", response=resp)
                continue
            raise  # other 4xx errors (bad request, auth, etc.) aren't worth retrying

        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    raise last_exc


def summarize_evidence(claim_text: str, passages: List[Dict[str, Any]], target_words: str = "100-150") -> str:
    """Step 8: produce a grounded evidence summary from retrieved passages only."""
    if not passages:
        return (
            f"No relevant evidence could be retrieved for this claim from the "
            f"searched sources: {claim_text}"
        )

    joined = "\n\n".join(
        f"[Source: {p.get('title') or p.get('url', 'unknown source')}]\n"
        f"{str(p.get('text', ''))[:PASSAGE_CHAR_LIMIT]}"
        for p in passages
    )
    prompt = (
        "You are summarizing evidence to help verify a claim.\n\n"
        f"Claim: {claim_text}\n\n"
        f"Below are passages retrieved from the web. Summarize ONLY the information "
        f"in these passages that is relevant to the claim, in {target_words} words. "
        "Do not add any information not present in the passages.\n\n"
        f"Passages:\n{joined}"
    )
    return _call_groq(prompt, max_tokens=250)


def justify_prediction(claim_text: str, evidence_summary: str, label: str, target_words: str = "100-120") -> str:
    """Step 9: write a justification for the predicted label, grounded in the summary."""
    prompt = (
        f"Claim: {claim_text}\n\n"
        f"Evidence: {evidence_summary}\n\n"
        f"Predicted label: {label}\n\n"
        f"Write a {target_words} word justification for this label, based only on the evidence above."
    )
    return _call_groq(prompt, max_tokens=220)
