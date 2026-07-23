"""
generate_subtask1_submission.py — Step 6 of the IndicClaimVer@FIRE-2026 project.

For each language's test claims: retrieves top-3 evidence from the test
evidence pool (using the fine-tuned retriever), classifies SUPPORTS/REFUTES
(using the fine-tuned classifier, run against the concatenation of the
top-3 evidence texts), and writes the required submission JSON.

Usage (run once per language):
    python generate_subtask1_submission.py \
        --test_claims "Test SubTask 1/subtask1_english_test.json" \
        --index_prefix indices/test_finetuned \
        --retriever_model finetuned_labse_retriever \
        --classifier_model finetuned_mdeberta_classifier \
        --output English_subtask1.json

Before running this for the first time, build the test index with the
fine-tuned retriever (only needs to be done once, reused for all 4 languages):
    python build_faiss_index.py \
        --evidence_pool "Test SubTask 1/evidence_pool_test.json" \
        --output_prefix indices/test_finetuned \
        --model finetuned_labse_retriever
"""

import argparse
import json

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from data_loader import load_claims_only
from retriever import EvidenceRetriever

ID2LABEL = {0: "SUPPORTS", 1: "REFUTES"}


def generate(test_claims_path, index_prefix, retriever_model, classifier_model, output_path, batch_size=16, max_length=256):
    print(f"Loading test claims from {test_claims_path} ...")
    claims = load_claims_only(test_claims_path)
    print(f"  {len(claims)} claims.")

    print("Loading retriever ...")
    retriever = EvidenceRetriever(index_prefix, retriever_model)

    print("Loading classifier ...")
    tokenizer = AutoTokenizer.from_pretrained(classifier_model)
    model = AutoModelForSequenceClassification.from_pretrained(classifier_model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    print("Retrieving top-3 evidence for every claim ...")
    claim_texts = [c["text"] for c in claims]
    all_results = retriever.search_batch(claim_texts, k=3, batch_size=batch_size)

    print("Classifying SUPPORTS/REFUTES ...")
    submission = []
    with torch.no_grad():
        for i in range(0, len(claims), batch_size):
            batch_claims = claims[i:i + batch_size]
            batch_results = all_results[i:i + batch_size]

            # Concatenate top-3 evidence texts as the classifier's evidence input —
            # gives it more context than just the top-1 result alone.
            evidence_inputs = [
                " ".join(text for (_id, text, _score) in results) for results in batch_results
            ]
            encodings = tokenizer(
                [c["text"] for c in batch_claims],
                evidence_inputs,
                truncation=True, padding=True, max_length=max_length, return_tensors="pt",
            ).to(device)
            logits = model(**encodings).logits
            preds = torch.argmax(logits, dim=1).cpu().tolist()

            for claim, results, pred in zip(batch_claims, batch_results, preds):
                evidence_texts = [text for (_id, text, _score) in results]
                # Safety net: the schema requires exactly 3 items. If retrieval somehow
                # returned fewer (shouldn't happen with a healthy pool, but just in case),
                # pad by repeating the last one rather than submitting an invalid entry.
                while len(evidence_texts) < 3:
                    evidence_texts.append(evidence_texts[-1] if evidence_texts else "")
                submission.append({
                    "ID": claim["id"],
                    "top_3_evidence": evidence_texts[:3],
                    "Prediction": ID2LABEL[pred],
                })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(submission, f, ensure_ascii=False)

    print(f"\nWrote {len(submission)} predictions to {output_path}")
    print("Next: validate this file with validate_submission.py before moving to the next language.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_claims", required=True)
    parser.add_argument("--index_prefix", required=True)
    parser.add_argument("--retriever_model", default="finetuned_labse_retriever")
    parser.add_argument("--classifier_model", default="finetuned_mdeberta_classifier")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    generate(args.test_claims, args.index_prefix, args.retriever_model,
              args.classifier_model, args.output, args.batch_size)
