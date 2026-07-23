"""
evaluate_classifier.py — evaluates the fine-tuned (or base, zero-shot)
classifier's macro-F1 on dev_subtask1.json, and prints a per-class
breakdown so class imbalance issues are visible, not hidden behind
one aggregate number.

Usage:
    python evaluate_classifier.py \
        --dev_file "SubTask 1/dev_subtask1.json" \
        --model_dir finetuned_mdeberta_classifier
"""

import argparse

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report

from data_loader import load_subtask1_labeled

LABEL2ID = {"SUPPORTS": 0, "REFUTES": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def evaluate(dev_file, model_dir, batch_size=16, max_length=256):
    print(f"Loading dev data from {dev_file} ...")
    dev_data = load_subtask1_labeled(dev_file)
    dev_data = [ex for ex in dev_data if ex["gold_evidence"] and ex["label"] in LABEL2ID]
    print(f"  {len(dev_data)} dev examples.")

    print(f"Loading model from {model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = [LABEL2ID[ex["label"]] for ex in dev_data]

    print("Running inference on dev set ...")
    with torch.no_grad():
        for i in range(0, len(dev_data), batch_size):
            batch = dev_data[i:i + batch_size]
            encodings = tokenizer(
                [ex["text"] for ex in batch],
                [ex["gold_evidence"] for ex in batch],
                truncation=True, padding=True, max_length=max_length, return_tensors="pt",
            ).to(device)
            logits = model(**encodings).logits
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())

    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    print(f"\nMacro-F1: {macro_f1:.4f}\n")
    print("Per-class breakdown:")
    print(classification_report(all_labels, all_preds, target_names=["SUPPORTS", "REFUTES"]))
    return macro_f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev_file", required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    evaluate(args.dev_file, args.model_dir, args.batch_size)
