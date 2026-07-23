"""
finetune_retriever.py — Step 4 of the IndicClaimVer@FIRE-2026 project.

Fine-tunes the embedding model (LaBSE by default) on (claim, gold evidence)
pairs from train_subtask1.json, using MultipleNegativesRankingLoss — a
standard contrastive loss: for each pair, the model is nudged to make the
claim's embedding closer to its own gold evidence, and (implicitly, via
the other examples in the same batch) further from other evidence texts.

Usage:
    python finetune_retriever.py \
        --train_file "SubTask 1/train_subtask1.json" \
        --base_model sentence-transformers/LaBSE \
        --output_dir finetuned_labse_retriever \
        --epochs 3 --batch_size 16

After this finishes, rebuild the FAISS index using the fine-tuned model:
    python build_faiss_index.py --evidence_pool "SubTask 1/evidence_pool.json" \
        --output_prefix indices/devtrain_finetuned --model finetuned_labse_retriever

Then re-run evaluate_retrieval.py pointing at indices/devtrain_finetuned
and compare Success@3/nDCG@3 to the baseline.
"""

import argparse

from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

from data_loader import load_subtask1_labeled


def finetune(train_file, base_model, output_dir, epochs, batch_size, warmup_steps):
    print(f"Loading training pairs from {train_file} ...")
    train_data = load_subtask1_labeled(train_file)
    train_data = [ex for ex in train_data if ex["gold_evidence"]]  # drop any incomplete rows
    print(f"  {len(train_data)} (claim, gold evidence) training pairs.")

    print(f"Loading base model {base_model} ...")
    model = SentenceTransformer(base_model)

    train_examples = [
        InputExample(texts=[ex["text"], ex["gold_evidence"]]) for ex in train_data
    ]
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    print(f"Fine-tuning for {epochs} epochs (batch size {batch_size}) ...")
    print("Watch the loss printed during training — it should trend downward.")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        output_path=output_dir,
        show_progress_bar=True,
    )

    print(f"\nFine-tuned model saved to {output_dir}")
    print("Next: rebuild the FAISS index with this model, then re-run evaluate_retrieval.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--base_model", default="sentence-transformers/LaBSE")
    parser.add_argument("--output_dir", default="finetuned_labse_retriever")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16,
                         help="Lower this (e.g. to 8) if you hit a GPU out-of-memory error.")
    parser.add_argument("--warmup_steps", type=int, default=100)
    args = parser.parse_args()

    finetune(args.train_file, args.base_model, args.output_dir, args.epochs, args.batch_size, args.warmup_steps)
