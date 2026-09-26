"""Compatibility adapter for server-side callers of the verifier."""

from typing import Any, Dict

from factcheck import check_claim as _check_claim


def check_claim(claim_text: str) -> Dict[str, Any]:
    result = _check_claim(claim_text)
    final_verdict = str(
        result.get("final_verdict", result.get("verdict", "NEEDS_REVIEW"))
    ).lower()
    final_score = float(result.get("final_score") or 0.0)
    result["verdict"] = (
        final_verdict
        if final_verdict in {"true", "false", "needs_review"}
        else "needs_review"
    )
    result["confidence_score"] = min(abs(final_score), 1.0)
    result["justification"] = result.get("combined_evidence") or result.get("evidence", "")
    return result
