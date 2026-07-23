"""
finetune_classifier.py — Step 5 of the IndicClaimVer@FIRE-2026 project.

Fine-tunes mDeBERTa-v3-base-mnli-xnli into a 2-class SUPPORTS/REFUTES
classifier, using (claim, gold evidence, label) triples from
train_subtask1.json. Uses transformers' Trainer API, which handles the
training loop, batching, and checkpointing for you.

Usage:
    python finetune_classifier.py \
        --train_file "SubTask 1/train_subtask1.json" \
        --base_model MoritzLaurer/mDeBERTa-v3-base-mnli-xnli \
        --output_dir finetuned_mdeberta_classifier \
        --epochs 4 --batch_size 8

After this finishes, evaluate it on dev_subtask1.json:
    python evaluate_classifier.py \
        --dev_file "SubTask 1/dev_subtask1.json" \
        --model_dir finetuned_mdeberta_classifier
"""

import argparse

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from sklearn.metrics import f1_score

from data_loader import load_subtask1_labeled

LABEL2ID = {"SUPPORTS": 0, "REFUTES": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class ClaimEvidenceDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=256):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        encoding = self.tokenizer(
            ex["text"],
            ex["gold_evidence"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item["labels"] = torch.tensor(LABEL2ID[ex["label"]], dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    macro_f1 = f1_score(labels, preds, average="macro")
    return {"macro_f1": macro_f1}


def finetune(train_file, base_model, output_dir, epochs, batch_size, learning_rate, dev_file=None):
    print(f"Loading training data from {train_file} ...")
    train_data = load_subtask1_labeled(train_file)
    train_data = [ex for ex in train_data if ex["gold_evidence"] and ex["label"] in LABEL2ID]
    print(f"  {len(train_data)} labeled training examples.")

    print(f"Loading base model {base_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=2, ignore_mismatched_sizes=True, torch_dtype=torch.float32
    )
    model.config.label2id = LABEL2ID
    model.config.id2label = ID2LABEL

    train_dataset = ClaimEvidenceDataset(train_data, tokenizer)

    eval_dataset = None
    if dev_file:
        dev_data = load_subtask1_labeled(dev_file)
        dev_data = [ex for ex in dev_data if ex["gold_evidence"] and ex["label"] in LABEL2ID]
        eval_dataset = ClaimEvidenceDataset(dev_data, tokenizer)
        print(f"  {len(dev_data)} dev examples for in-training evaluation.")

    training_args = TrainingArguments(
        output_dir=output_dir + "_checkpoints",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=50,
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="macro_f1" if eval_dataset is not None else None,
        # DeBERTa-v3 is prone to NaN loss under mixed precision (a known issue with
        # its disentangled attention mechanism) — force full fp32 precision to avoid it.
        fp16=False,
        bf16=False,
        max_grad_norm=1.0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics if eval_dataset is not None else None,
    )

    print(f"Fine-tuning for {epochs} epochs (batch size {batch_size}) ...")
    trainer.train()

    print(f"Saving final model to {output_dir} ...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\nFine-tuned classifier saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--dev_file", default=None,
                         help="Optional — if given, evaluates macro-F1 on dev after each epoch during training.")
    parser.add_argument("--base_model", default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
    parser.add_argument("--output_dir", default="finetuned_mdeberta_classifier")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8,
                         help="Lower this (e.g. to 4) if you hit a GPU out-of-memory error.")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    args = parser.parse_args()

    finetune(args.train_file, args.base_model, args.output_dir, args.epochs,
              args.batch_size, args.learning_rate, args.dev_file)
