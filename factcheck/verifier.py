"""Public API for live claim verification."""

import time
from typing import Any, Dict, Optional

from factcheck.classifier import ClaimClassifier
from factcheck.retrieval import MIN_SIMILARITY, retrieve_evidence
from factcheck.summarize import justify_prediction


SUPPORT_THRESHOLD = 0.85
REVIEW_THRESHOLD = 0.60
_DEFAULT_CLASSIFIER: Optional[ClaimClassifier] = None


def get_signed_score(verdict: str, confidence: float) -> float:
    """Convert a binary verdict and confidence to a signed support score."""
    normalized = str(verdict).strip().upper()
    if normalized in ("TRUE", "SUPPORTS"):
        return float(confidence)
    if normalized in ("FALSE", "REFUTES"):
        return -float(confidence)
    return 0.0


def _check_local_claim(
    claim: str,
    language: str,
    max_passages: int,
    classifier: Optional[ClaimClassifier],
    include_justification: bool,
) -> Dict[str, Any]:
    """Run the existing retrieval, summarization, and classifier pipeline."""
    retrieval_timings: Dict[str, float] = {}
    retrieval_started = time.perf_counter()
    try:
        ranked_passages = retrieve_evidence(
            claim,
            language=language,
            max_passages=max_passages,
            timings_ms=retrieval_timings,
        )
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        retrieval_timings["retrieval_total"] = round(retrieval_ms, 1)
    except RuntimeError as exc:
        return {
            "claim": claim,
            "language": language,
            "verdict": "needs_review",
            "confidence": None,
            "support_threshold": SUPPORT_THRESHOLD,
            "review_threshold": REVIEW_THRESHOLD,
            "evidence": "",
            "sources": [],
            "reason": "search_provider_error",
            "error": str(exc),
            "performance_ms": {
                **retrieval_timings,
                "retrieval_total": round(
                    (time.perf_counter() - retrieval_started) * 1000, 1
                ),
            },
        }

    passages = [
        passage
        for passage in ranked_passages
        if passage.get("_relevance_score", 1.0) >= MIN_SIMILARITY
    ]
    evidence = "\n\n".join(
        f"[Source: {passage.get('title') or passage.get('url', 'unknown source')}]\n"
        f"{str(passage.get('text', ''))[:700]}"
        for passage in passages
        if str(passage.get("text", "")).strip()
    )
    sources = [
        {
            "title": passage.get("title", ""),
            "url": passage.get("url", ""),
            **(
                {"relevance": round(passage["_relevance_score"], 3)}
                if "_relevance_score" in passage
                else {}
            ),
        }
        for passage in ranked_passages
        if passage.get("title") or passage.get("url")
    ]
    result: Dict[str, Any] = {
        "claim": claim,
        "language": language,
        "verdict": "needs_review",
        "confidence": None,
        "support_threshold": SUPPORT_THRESHOLD,
        "review_threshold": REVIEW_THRESHOLD,
        "evidence": evidence,
        "sources": sources,
    }

    if not evidence.strip():
        result["reason"] = "no_relevant_evidence"
        result["performance_ms"] = retrieval_timings
        return result

    global _DEFAULT_CLASSIFIER
    classifier_started = time.perf_counter()
    if classifier is None:
        if _DEFAULT_CLASSIFIER is None:
            _DEFAULT_CLASSIFIER = ClaimClassifier()
        classifier = _DEFAULT_CLASSIFIER
    classifier_load_ms = (time.perf_counter() - classifier_started) * 1000
    source_context = "\n\n".join(
        f"{passage.get('title', '')}\n{str(passage.get('text', ''))[:500]}"
        for passage in passages
    )
    classification_evidence = source_context
    inference_started = time.perf_counter()
    label, classifier_confidence, support_confidence = classifier.predict(
        claim, classification_evidence
    )
    classifier_inference_ms = (time.perf_counter() - inference_started) * 1000
    result["performance_ms"] = {
        **retrieval_timings,
        "classifier_load": round(classifier_load_ms, 1),
        "classifier_inference": round(classifier_inference_ms, 1),
    }
    result["confidence"] = support_confidence
    result["classifier_confidence"] = classifier_confidence

    if classifier_confidence > SUPPORT_THRESHOLD:
        verdict = "true" if label == "SUPPORTS" else "false"
    elif classifier_confidence >= REVIEW_THRESHOLD:
        verdict = "needs_review"
        result["reason"] = "classifier_confidence_in_review_band"
    else:
        verdict = "needs_review"
        result["reason"] = "classifier_confidence_below_review_threshold"

    if verdict == "needs_review":
        return result

    result["verdict"] = verdict
    if include_justification:
        justification_started = time.perf_counter()
        result["justification"] = justify_prediction(claim, evidence, label)
        result["performance_ms"]["justification"] = round(
            (time.perf_counter() - justification_started) * 1000, 1
        )
    return result


def check_claim(
    claim: str,
    language: str = "english",
    max_passages: int = 3,
    classifier: Optional[ClaimClassifier] = None,
    include_justification: bool = False,
) -> Dict[str, Any]:
    """Check a claim with the local retrieval, summary, and classifier pipeline."""
    claim = claim.strip()
    if not claim:
        raise ValueError("claim must not be empty")
    if max_passages < 1:
        raise ValueError("max_passages must be at least 1")

    local_started = time.perf_counter()
    result = _check_local_claim(
        claim,
        language,
        max_passages,
        classifier,
        include_justification,
    )
    elapsed_ms = (time.perf_counter() - local_started) * 1000
    verdict = str(result.get("verdict", "needs_review")).lower()
    confidence = result.get("classifier_confidence")
    classifier_ran = confidence is not None
    if confidence is None:
        confidence = result.get("confidence") or 0.0
    score = get_signed_score(verdict, float(confidence))
    stage_timings = result.get("performance_ms", {})
    stage_timings["local_pipeline"] = round(elapsed_ms, 1)
    stage_timings["total"] = round(elapsed_ms, 1)
    result.update(
        {
            "final_verdict": verdict.upper(),
            "final_score": score,
            "local_score": score,
            "confidence": float(confidence) if classifier_ran else None,
            "confidence_kind": (
                "local_classifier_confidence" if classifier_ran else "not_evaluated"
            ),
            "combined_evidence": result.get("evidence", ""),
            "performance_ms": stage_timings,
        }
    )
    return result