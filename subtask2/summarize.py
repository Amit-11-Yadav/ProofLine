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
from typing import List, Dict, Any

import requests

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"


def _call_groq(prompt: str, max_tokens: int = 300, temperature: float = 0.2) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY environment variable not set. Get a free key at "
            "https://console.groq.com and run (Windows cmd): set GROQ_API_KEY=your_key_here"
        )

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
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def summarize_evidence(claim_text: str, passages: List[Dict[str, Any]], target_words: str = "100-150") -> str:
    """Step 8: produce a grounded evidence summary from retrieved passages only."""
    if not passages:
        return (
            f"No relevant evidence could be retrieved for this claim from the "
            f"searched sources: {claim_text}"
        )

    joined = "\n\n".join(
        f"[Source: {p.get('title') or p.get('url', 'unknown source')}]\n{str(p.get('text', ''))[:1500]}"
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
