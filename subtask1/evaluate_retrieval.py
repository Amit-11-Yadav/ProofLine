"""
evaluate_retrieval.py — Step 3b of the IndicClaimVer@FIRE-2026 project.

Measures Success@3 and nDCG@3 for the retriever against dev_subtask1.json,
where the gold (correct) evidence text for each claim is known. Run this
BEFORE and AFTER fine-tuning (Step 4) to confirm fine-tuning actually helps.

Usage:
    python evaluate_retrieval.py \
        --dev_file "IndicClaimVer@FIRE/SubTask 1/dev_subtask1.json" \
        --index_prefix indices/devtrain \
        --model sentence-transformers/LaBSE
"""

import argparse
import math

from data_loader import load_subtask1_labeled
from retriever import EvidenceRetriever


def evaluate(dev_file, index_prefix, model_name, k=3):
    dev_examples = load_subtask1_labeled(dev_file)
    retriever = EvidenceRetriever(index_prefix, model_name)

    claim_texts = [ex["text"] for ex in dev_examples]
    gold_evidences = [ex["gold_evidence"] for ex in dev_examples]

    print(f"Running retrieval for {len(claim_texts)} dev claims ...")
    all_results = retriever.search_batch(claim_texts, k=k)

    success_count = 0
    ndcg_total = 0.0

    for gold, results in zip(gold_evidences, all_results):
        retrieved_texts = [text for (_id, text, _score) in results]
        if gold in retrieved_texts:
            success_count += 1
            rank = retrieved_texts.index(gold) + 1  # 1-indexed
            ndcg_total += 1.0 / math.log2(rank + 1)
        # else: contributes 0 to both success and nDCG

    n = len(dev_examples)
    success_at_k = success_count / n
    ndcg_at_k = ndcg_total / n

    print(f"\nResults on {n} dev claims:")
    print(f"  Success@{k}: {success_at_k:.4f}")
    print(f"  nDCG@{k}:    {ndcg_at_k:.4f}")
    return success_at_k, ndcg_at_k


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev_file", required=True)
    parser.add_argument("--index_prefix", required=True)
    parser.add_argument("--model", default="sentence-transformers/LaBSE")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    evaluate(args.dev_file, args.index_prefix, args.model, args.k)
