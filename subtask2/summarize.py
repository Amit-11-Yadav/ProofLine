"""
subtask2/summarize.py — Steps 8 & 9 of the plan: LLM-based evidence
summarization and justification, now via a local Ollama model instead of
Groq's hosted API (no API key, no rate limits, everything runs on your
own machine).

Setup:
  1. Install Ollama: https://ollama.com/download
  2. Pull a model:     ollama pull llama3.1:8b
  3. Ollama serves on http://localhost:11434 automatically in the
     background — nothing else to start.

Override the model or host without editing code:
  set OLLAMA_MODEL=qwen2.5:7b        (Windows cmd)
  set OLLAMA_HOST=http://localhost:11434
"""

import os
import time
from typing import List, Dict, Any

import requests

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_URL = f"{OLLAMA_HOST.rstrip('/')}/api/chat"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")

# Passage truncation length in characters — local models have smaller
# context windows than hosted ones by default (Ollama's default num_ctx
# is 2048-4096 depending on the model), so passages are kept short to
# leave room for the prompt + response.
PASSAGE_CHAR_LIMIT = 700

# Shared sentinel prefix so generate_submission.py can detect "no evidence"
# by construction instead of guessing from placeholder text. Anything
# starting with this string is guaranteed to carry zero evidentiary content,
# no matter how it got produced.
NO_EVIDENCE_PREFIX = "No relevant evidence could be retrieved for this claim"

# Marker the model is instructed to output verbatim when passages WERE
# retrieved but none of them are actually relevant to the claim. This is
# the fix for the original bug: "passages exist" is not the same as
# "passages are relevant," and only checking for zero passages let
# irrelevant-but-nonempty evidence slip through to the classifier.
NO_EVIDENCE_MARKER = "NO_RELEVANT_EVIDENCE"

# Backstop for when the model ignores the marker instruction and just
# explains in prose that nothing was relevant. Not the primary mechanism —
# the explicit marker is — but local 8B models don't always follow
# formatting instructions perfectly, so this catches it anyway.
_NO_EVIDENCE_PHRASES = [
    "no relevant information",
    "none of the passages",
    "none of these passages",
    "does not contain any information",
    "do not contain any information",
    "no information relevant",
    "not mentioned in the passages",
    "no mention of",
    "not contain any relevant",
    "no relevant evidence",
    "do not mention",
    "does not mention",
]


def _looks_like_no_relevant_evidence(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in _NO_EVIDENCE_PHRASES)


def has_sufficient_evidence(summary: str) -> bool:
    """True only if summary is non-empty, real evidence text — never true
    for the no-evidence sentinel or for blank/whitespace-only output."""
    return bool(summary) and not summary.strip().startswith(NO_EVIDENCE_PREFIX)


def _call_ollama(prompt: str, max_tokens: int = 300, temperature: float = 0.2,
                  max_retries: int = 4) -> str:
    """Calls a local Ollama model via /api/chat, retrying on connection
    errors (e.g. Ollama still loading the model into memory on first call)
    instead of dying immediately. No rate-limit handling needed — it's
    your own machine, not a shared free tier."""
    last_exc = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "num_ctx": 4096,  # plenty for these prompts; keeps VRAM
                                          # use predictable on a 6GB card
                    },
                },
                timeout=120,  # local inference on CPU can be slow, especially cold-start
            )
        except requests.exceptions.ConnectionError as exc:
            last_exc = exc
            wait_s = min(2 ** attempt * 2, 20)
            print(f"[ollama] connection failed (is 'ollama serve' running?), "
                  f"waiting {wait_s:.0f}s (attempt {attempt + 1}/{max_retries})")
            time.sleep(wait_s)
            continue

        if resp.status_code == 404:
            raise RuntimeError(
                f"Ollama model '{OLLAMA_MODEL}' not found. Pull it first: "
                f"ollama pull {OLLAMA_MODEL}"
            )

        try:
            resp.raise_for_status()
        except requests.exceptions.HTTPError:
            if resp.status_code >= 500:
                wait_s = min(2 ** attempt, 20)
                print(f"[ollama] {resp.status_code} server error, waiting {wait_s:.0f}s "
                      f"(attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_s)
                last_exc = requests.exceptions.HTTPError(f"{resp.status_code} server error", response=resp)
                continue
            raise

        data = resp.json()
        return data["message"]["content"].strip()

    raise RuntimeError(
        f"Could not reach Ollama at {OLLAMA_HOST} after {max_retries} attempts. "
        f"Make sure Ollama is installed and running, and that '{OLLAMA_MODEL}' "
        f"has been pulled (ollama pull {OLLAMA_MODEL})."
    ) from last_exc


def summarize_evidence(claim_text: str, passages: List[Dict[str, Any]], target_words: str = "100-150") -> str:
    """Step 8: produce a grounded evidence summary from retrieved passages only."""
    if not passages:
        return f"{NO_EVIDENCE_PREFIX} from the searched sources: {claim_text}"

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
        f"If, and only if, NONE of the passages contain information relevant to "
        f"the claim, do not summarize them at all — reply with exactly this one "
        f"line and nothing else: {NO_EVIDENCE_MARKER}\n\n"
        f"Passages:\n{joined}"
    )
    raw = _call_ollama(prompt, max_tokens=250)

    if NO_EVIDENCE_MARKER in raw or _looks_like_no_relevant_evidence(raw):
        # Route into the same sentinel the zero-passages case uses, so
        # has_sufficient_evidence() catches this exactly the same way —
        # one gate, not two different code paths to keep in sync.
        return (
            f"{NO_EVIDENCE_PREFIX} (passages were retrieved but none were "
            f"relevant to this claim): {claim_text}"
        )

    return raw


def justify_prediction(claim_text: str, evidence_summary: str, label: str, target_words: str = "100-120") -> str:
    """Step 9: write a justification for the predicted label, grounded in the summary.

    Refuses outright if there's no real evidence to ground it in — this is
    the last line of defense against generating a fabricated justification
    for a claim that was never actually verified. The real gate belongs in
    generate_submission.py (which shouldn't call this function at all in
    that case), but this makes the failure loud rather than silent if that
    gate is ever bypassed."""
    if not has_sufficient_evidence(evidence_summary):
        raise ValueError(
            "justify_prediction() called with no real evidence — this claim "
            "should have been flagged for review instead of classified."
        )
    prompt = (
        f"Claim: {claim_text}\n\n"
        f"Evidence: {evidence_summary}\n\n"
        f"Predicted label: {label}\n\n"
        f"Write a {target_words} word justification for this label, based only on the evidence above."
    )
    return _call_ollama(prompt, max_tokens=220)