"""
subtask2/classify.py — reuses the Subtask 1 fine-tuned mDeBERTa classifier
(Step 5) to predict SUPPORTS/REFUTES for Subtask 2, per Step 9 of the plan.

The plan is explicit that no separate Subtask-2 classifier should be
trained — there's no labeled (claim, evidence) data for it, so the
Subtask 1 model is reused as-is on (claim, evidence_summary) pairs.

Label mapping is read directly from the saved model's config.json
(id2label), rather than hardcoded, so this can't silently produce
backwards predictions if the training-time label order changes.
"""

import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL_DIR = REPO_ROOT / "subtask1" / "finetuned_mdeberta_classifier"


class VeracityClassifier:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR):
        model_dir = str(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

        raw_id2label = dict(self.model.config.id2label)
        self.id2label = {int(k): str(v).upper() for k, v in raw_id2label.items()}

    @torch.no_grad()
    def predict(self, claim_text: str, evidence_text: str) -> str:
        inputs = self.tokenizer(
            claim_text, evidence_text,
            return_tensors="pt", truncation=True, max_length=512, padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits
        pred_id = int(torch.argmax(logits, dim=-1).item())

        label = self.id2label.get(pred_id)
        if label not in ("SUPPORTS", "REFUTES"):
            # Defensive fallback matching the mapping documented in the
            # project plan/README (SUPPORTS -> 0, REFUTES -> 1), in case
            # the saved config doesn't have clean string labels.
            label = "SUPPORTS" if pred_id == 0 else "REFUTES"
        return label
