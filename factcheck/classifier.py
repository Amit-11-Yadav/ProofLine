"""Load the trained claim/evidence classifier for live verification."""

import os
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

REPO_ROOT = Path(__file__).resolve().parent.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "classifier"


class ClaimClassifier:

    def __init__(self, model_dir=None):

        model_dir = model_dir or os.environ.get(
            "FACTCHECK_CLASSIFIER_MODEL", DEFAULT_MODEL_DIR
        )

        model_dir = str(model_dir)

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)

        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model.to(self.device)

        self.model.eval()

        raw_mapping = dict(self.model.config.id2label)

        # Normalize common training-time label variants once at the model boundary.
        def _to_spec_label(raw_label: str) -> str:
            v = str(raw_label).upper()
            if v.startswith("SUPPORT"):
                return "SUPPORTS"
            if v.startswith("REFUT"):
                return "REFUTES"
            return v  # unexpected label - passed through as-is, not silently coerced

        self.id2label = {
            int(k): _to_spec_label(v)
            for k, v in raw_mapping.items()
        }
        self.support_id = next(
            (index for index, label in self.id2label.items() if label == "SUPPORTS"),
            0,
        )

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
        support_confidence = float(probs[0, self.support_id].item())

        label = self.id2label.get(pred_id)

        if label not in ("SUPPORTS", "REFUTES"):
            label = "SUPPORTS" if pred_id == 0 else "REFUTES"

        return label, confidence, support_confidence