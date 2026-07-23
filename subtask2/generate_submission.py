"""
subtask2/generate_submission.py — Step 10 of the plan: produces one of the
4 required Subtask 2 JSON submission files, running the real pipeline:
 
    claim
      -> retrieve_evidence()      [Step 7: search + Wikipedia + fetch + dedup]
      -> summarize_evidence()     [Step 8: Groq/Llama grounded summary]
      -> VeracityClassifier.predict()  [Step 9: reused Subtask 1 mDeBERTa]
      -> justify_prediction()     [Step 9: Groq/Llama justification]
 
Required environment variables (Windows cmd):
    set SERPER_API_KEY=your_key_here
    set GROQ_API_KEY=your_key_here
 
Usage (run from the repo root, once per language):
    python -m subtask2.generate_submission ^
        --test_claims "data/Test SubTask 2/subtask2_english_test.json" ^
        --language english ^
        --output subtask2/outputs/English_subtask2.json
 
Then validate:
    python subtask1/validate_submission.py --subtask 2 ^
        --submission subtask2/outputs/English_subtask2.json ^
        --test_claims "data/Test SubTask 2/subtask2_english_test.json"
"""
 
import argparse
import sys
import time
from pathlib import Path
 
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
 
from subtask2.retrieval import retrieve_evidence, load_claims, write_submission, detect_language
from subtask2.summarize import summarize_evidence, justify_prediction
from subtask2.classify import VeracityClassifier
 
 
def generate_subtask2_submission(
    test_claims_path: str,
    output_path: str,
    language: str = None,
    sleep_between: float = 0.5,
    limit: int = None,
):
    claims = load_claims(test_claims_path)
    if limit:
        claims = claims[:limit]
 
    classifier = VeracityClassifier()
    records = []
 
    for i, entry in enumerate(claims):
        claim_id = entry["ID"]
        claim_text = entry.get("Text") or entry.get("text") or ""
        lang = language or detect_language(claim_id)
 
        try:
            passages = retrieve_evidence(claim_text, language=lang)
        except RuntimeError:
            # Missing API key — fail loudly and stop, rather than silently
            # writing fabricated placeholder evidence like the old draft did.
            raise
        except Exception as exc:
            print(f"[warn] retrieval failed for {claim_id}: {exc}")
            passages = []
 
        summary = summarize_evidence(claim_text, passages)
        label = classifier.predict(claim_text, summary)
        justification = justify_prediction(claim_text, summary, label)
 
        records.append({
            "ID": claim_id,
            "Evidence": summary,
            "Prediction": label,
            "Justification": justification,
        })
 
        print(f"[{i + 1}/{len(claims)}] {claim_id} -> {label}")
        time.sleep(sleep_between)  # be polite to free-tier API rate limits
 
    write_submission(output_path, records)
    print(f"\nWrote {len(records)} records to {output_path}")
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_claims", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--language", default=None, choices=["english", "hindi", "bengali", "codemix"])
    parser.add_argument("--sleep", type=float, default=0.5, help="Seconds to sleep between claims.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N claims (for testing).")
    args = parser.parse_args()
 
    generate_subtask2_submission(
        args.test_claims, args.output,
        language=args.language, sleep_between=args.sleep, limit=args.limit,
    )
 
