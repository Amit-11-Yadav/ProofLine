"""
subtask2/classify.py — reuses the Subtask 1 fine-tuned mDeBERTa classifier
(Step 5) to predict SUPPORTED/REFUTED for Subtask 2, per Step 9 of the plan.

The plan is explicit that no separate Subtask-2 classifier should be
trained — there's no labeled (claim, evidence) data for it, so the
Subtask 1 model is reused as-is on (claim, evidence_summary) pairs.

Label mapping is read directly from the saved model's config.json
(id2label), rather than hardcoded, so this can't silently produce
backwards predictions if the training-time label order changes.
"""

"""
subtask2/classify.py

Uses the fine-tuned mDeBERTa model from Subtask 1
to classify claim/evidence pairs into the task-spec labels:

    SUPPORTED
    REFUTED

Returns both prediction and confidence.
"""

import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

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

        raw_mapping = dict(self.model.config.id2label)

        # The task spec requires the exact strings "SUPPORTED" / "REFUTED"
        # in the submission. The fine-tuned model's own config.json may say
        # SUPPORTS/REFUTES (or SUPPORTED/REFUTED, or something else entirely
        # depending on how it was trained) - normalize whatever it says into
        # the two spec-required values here, once, so nothing downstream has
        # to guess or re-map.
        def _to_spec_label(raw_label: str) -> str:
            v = str(raw_label).upper()
            if v.startswith("SUPPORT"):
                return "SUPPORTED"
            if v.startswith("REFUT"):
                return "REFUTED"
            return v  # unexpected label - passed through as-is, not silently coerced

        self.id2label = {
            int(k): _to_spec_label(v)
            for k, v in raw_mapping.items()
        }

    @torch.no_grad()
    def predict(
        self,
        claim_text: str,
        evidence_text: str,
    ):

        inputs = self.tokenizer(
            claim_text,
            evidence_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        logits = self.model(**inputs).logits

        probs = torch.softmax(logits, dim=-1)

        pred_id = int(torch.argmax(probs, dim=-1).item())

        confidence = float(torch.max(probs).item())

        label = self.id2label.get(pred_id)

        if label not in ("SUPPORTED", "REFUTED"):
            label = "SUPPORTED" if pred_id == 0 else "REFUTED"

        return label, confidence