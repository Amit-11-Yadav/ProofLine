# IndicClaimVer@FIRE-2026 — Multilingual Claim Verification Pipeline

A complete pipeline for **IndicClaimVer@FIRE-2026**, a shared task on claim verification and evidence retrieval across **English, Hindi, Bengali, and CodeMix**. This repo covers both subtasks end-to-end — from raw organizer data to validated submission files — with fine-tuned retrieval and classification models released on Hugging Face.

> No baseline system was provided by the organizers for either subtask. Everything here — retriever, classifier, and the open-web evidence pipeline — was built from scratch on top of pretrained multilingual models.

## Trained Models

| Model | Purpose | Base model | Link |
|---|---|---|---|
| `indicclaimver-labse-retriever` | Subtask 1 evidence retrieval (fine-tuned on claim → gold evidence pairs) | `sentence-transformers/LaBSE` | [HF Hub](https://huggingface.co/harshdevjha/indicclaimver-labse-retriever) |
| `indicclaimver-mdeberta-classifier` | SUPPORTS/REFUTES veracity classification (used in both subtasks) | `mDeBERTa-v3-base-mnli-xnli` | [HF Hub](https://huggingface.co/harshdevjha/indicclaimver-mdeberta-classifier) |

Both can be loaded directly:

```python
# Retriever
from sentence_transformers import SentenceTransformer
retriever = SentenceTransformer("harshdevjha/indicclaimver-labse-retriever")

# Classifier
from transformers import pipeline
classify = pipeline("text-classification", model="harshdevjha/indicclaimver-mdeberta-classifier")
```

## Task Overview

| | Subtask 1 — Evidence Selection + Veracity (Closed Evidence) | Subtask 2 — End-to-End Verification (Open Evidence) |
|---|---|---|
| **Input** | Claim + a fixed evidence pool | Claim only |
| **Output** | Top-3 most relevant evidence texts + `SUPPORTS`/`REFUTES` | Structured evidence summary + `SUPPORTS`/`REFUTES` + justification |
| **Evidence source** | Provided evidence pool (13,333 items dev / 28,618 items test) | Open web (Indian fact-check sites, news outlets, Wikipedia) |

**Label spec:** confirmed directly against the organizers' ground-truth data — every labeled example uses exactly `SUPPORTS` / `REFUTES`. There is no third "not enough info" label in this task, which shapes how no-evidence cases are handled (see below).

## About the Dataset (provided by organizers)

| File | Items | Fields | Used for |
|---|---|---|---|
| `SubTask 1/train_subtask1.json` | 4,536 | `ID`, `Text`, `Evidence`, `Label` | Fine-tuning the retriever and classifier |
| `SubTask 1/dev_subtask1.json` | 1,134 | Same as above | Validation / reporting metrics |
| `SubTask 1/evidence_pool.json` | 13,333 | `ID`, `Evidence` | Dev/train-time retrieval corpus |
| `SubTask 2/dev_subtask2.json` | 631 | `ID`, `Text`, `Label` | Validation for the open-evidence pipeline |
| `Test SubTask 1/subtask1_{english,hindi,bengali,codemix}_test.json` | — | `ID`, `Text` | Final Subtask 1 predictions |
| `Test SubTask 1/evidence_pool_test.json` | 28,618 | `ID`, `evidence` | Test-time retrieval corpus |
| `Test SubTask 2/subtask2_{english,hindi,bengali,codemix}_test.json` | — | `ID`, `Text` | Final Subtask 2 predictions |

**A quirk to know about:** the train/dev evidence pool uses the key `"Evidence"` (capital E), while the test evidence pool uses `"evidence"` (lowercase). `subtask1/data_loader.py` normalizes this automatically — you don't need to handle it yourself, but it's worth knowing if you write your own loading code.

The `data/` folder itself is **not committed** to this repo (organizer-provided, and too large) — you'll need to request it from the shared task organizers and place it under `data/` following the structure below.

## How the Pipeline Works

**Subtask 1 (closed evidence):**
1. Build a FAISS vector index over the evidence pool using LaBSE sentence embeddings.
2. Fine-tune LaBSE on `(claim, gold evidence)` pairs from the training set to specialize it for this retrieval task.
3. Fine-tune mDeBERTa on `(claim, gold evidence, label)` triples for veracity classification.
4. At inference: embed the claim, retrieve top-3 evidence via FAISS, classify SUPPORTS/REFUTES.

**Subtask 2 (open evidence):**
1. Retrieve candidate evidence via domain-restricted search (Indian fact-check sites and news outlets) plus the Wikipedia API.
2. Deduplicate retrieved passages by embedding similarity.
3. Summarize/justify using a **local Ollama model** (`llama3.1:8b`) — constrained to only draw from retrieved passages, so there's no hosted API dependency or rate limit for this step.
4. Classify SUPPORTS/REFUTES by reusing the fine-tuned Subtask 1 classifier.

All models are pretrained-then-fine-tuned; nothing is trained from scratch.

## Results (on organizer-provided dev data)

| Metric | Off-the-shelf LaBSE | Fine-tuned LaBSE (this repo) |
|---|---|---|
| Success@3 | 0.664 | **0.793** |
| nDCG@3 | 0.464 | **0.502** |

| Classifier | Macro-F1 | SUPPORTS F1 | REFUTES F1 |
|---|---|---|---|
| Fine-tuned mDeBERTa | **0.89** | 0.92 | 0.85 |

## Repository Structure

```
IndicClaim-FIRE/
├── README.md
├── IndicClaimVer_Final_Plan.md        # Detailed step-by-step implementation plan
├── requirements.txt
├── .gitignore
│
├── subtask1/                          # Closed-domain retrieval + veracity prediction
│   ├── data_loader.py                 # Loads/normalizes all dataset files (Evidence/evidence key quirk handled here)
│   ├── validate_submission.py         # Validator for both subtasks' submission JSON files
│   ├── build_faiss_index.py           # Builds FAISS index from an evidence pool
│   ├── retriever.py                   # EvidenceRetriever: search() / search_batch() over a FAISS index
│   ├── finetune_retriever.py          # Fine-tunes LaBSE on (claim, gold evidence) pairs
│   ├── evaluate_retrieval.py          # Success@3 / nDCG@3 on dev_subtask1.json
│   ├── finetune_classifier.py         # Fine-tunes mDeBERTa on (claim, gold evidence, label) triples
│   ├── evaluate_classifier.py         # Macro-F1 + per-class report on dev_subtask1.json
│   ├── generate_subtask1_submission.py # Produces the 4 Subtask 1 submission files
│   └── outputs/
│       ├── English_subtask1.json
│       ├── Hindi_subtask1.json
│       ├── Bengali_subtask1.json
│       └── CodeMix_subtask1.json
│
├── subtask2/                          # Open-domain retrieval + summarization + veracity
│   ├── retrieval.py                   # Domain-restricted web search + Wikipedia + fetch + dedup
│   ├── summarize.py                   # Ollama-based evidence summarization & justification
│   ├── classify.py                    # Reuses the fine-tuned Subtask 1 classifier (SUPPORTS/REFUTES)
│   ├── generate_submission.py         # Orchestrates retrieval → summarization → classification → justification
│   ├── retry_flagged.py               # Retries claims sitting in a *_needs_review.json file
│   ├── recover_lost_codemix.py        # Reconciles main + review files against the test set (finds truly missing IDs)
│   ├── rebuild_review_files.py        # Rebuilds a *_needs_review.json file from scratch via diff, if it's ever lost
│   └── outputs/
│       ├── English_subtask2.json
│       ├── Hindi_subtask2.json
│       ├── Bengali_subtask2.json
│       ├── Codemix_subtask2.json
│       └── quality_flagged_for_requalify.json  # Audit trail: claims where the justifier disagreed/refused
│
├── diagnose_missing.py                 # Stage-by-stage diagnostic for why a claim has no evidence
│                                        # (search → fetch → Wikipedia → dedup → summarizer)
│
├── data/                                # Dataset (provided by organizers, not committed — see "About the Dataset")
│   ├── SubTask 1/
│   ├── SubTask 2/
│   ├── Test SubTask 1/
│   └── Test SubTask 2/
│
└── tests/
    └── test_subtask2_utils.py
```

## Setup

```bash
git clone https://github.com/harshdevjha/IndicClaim-FIRE.git
cd IndicClaim-FIRE
python -m venv venv
source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

A GPU is required for the fine-tuning steps (a free Google Colab GPU is sufficient). CPU is fine for data loading, inference, and validation. If you just want to *use* the already fine-tuned models from Hugging Face, you can skip the fine-tuning steps entirely.

You'll also need:

- **Ollama installed locally** ([ollama.com/download](https://ollama.com/download)), with a model pulled: `ollama pull llama3.1:8b`. Ollama serves on `http://localhost:11434` automatically — nothing else to start. Override via the `OLLAMA_MODEL` / `OLLAMA_HOST` env vars.
- A **search API key** (`SERPER_API_KEY`) for Subtask 2 open-web retrieval.
- A **Hugging Face token** (`HF_TOKEN`) if you use gated models like mDeBERTa.

## Quick Start

### 0. Sanity Check

```bash
cd subtask1
python data_loader.py --data_root "../data"
```

### Option A — Use the pretrained models from Hugging Face (recommended for most users)

Skip straight to building the test-time index and generating predictions:

```bash
cd subtask1
python build_faiss_index.py --evidence_pool "../data/Test SubTask 1/evidence_pool_test.json" \
  --output_prefix indices/test_finetuned --model harshdevjha/indicclaimver-labse-retriever
python generate_subtask1_submission.py --test_claims "../data/Test SubTask 1/subtask1_english_test.json" \
  --index_prefix indices/test_finetuned --model harshdevjha/indicclaimver-mdeberta-classifier \
  --output outputs/English_subtask1.json
# repeat for hindi/bengali/codemix
```

### Option B — Reproduce fine-tuning from scratch

```bash
cd subtask1
python build_faiss_index.py --evidence_pool "../data/SubTask 1/evidence_pool.json" --output_prefix indices/devtrain
python evaluate_retrieval.py --dev_file "../data/SubTask 1/dev_subtask1.json" --index_prefix indices/devtrain
python finetune_retriever.py --train_file "../data/SubTask 1/train_subtask1.json"
python finetune_classifier.py --train_file "../data/SubTask 1/train_subtask1.json" --dev_file "../data/SubTask 1/dev_subtask1.json"
python evaluate_classifier.py --dev_file "../data/SubTask 1/dev_subtask1.json" --model_dir finetuned_mdeberta_classifier
python build_faiss_index.py --evidence_pool "../data/Test SubTask 1/evidence_pool_test.json" --output_prefix indices/test_finetuned --model finetuned_labse_retriever
python generate_subtask1_submission.py --test_claims "../data/Test SubTask 1/subtask1_english_test.json" --index_prefix indices/test_finetuned --output outputs/English_subtask1.json
# repeat generate_subtask1_submission.py for hindi/bengali/codemix
```

### Subtask 2

```bash
cd subtask2
export SERPER_API_KEY=your_key_here
python -m subtask2.generate_submission --test_claims "../data/Test SubTask 2/subtask2_english_test.json" --language english --output outputs/English_subtask2.json
# repeat for hindi/bengali/codemix
```

If a run gets interrupted or claims end up flagged with no evidence:

```bash
python retry_flagged.py --output outputs/English_subtask2.json --language english
```

If a `*_needs_review.json` file is ever lost or deleted, rebuild it from the main output + test file (no data is actually lost — it's a diff, not a restore):

```bash
python rebuild_review_files.py --test_claims "../data/Test SubTask 2/subtask2_english_test.json" --output outputs/English_subtask2.json
```

To understand *why* a specific claim has no evidence (search vs. fetch vs. Wikipedia vs. summarizer):

```bash
python ../diagnose_missing.py --review_file outputs/English_subtask2_needs_review.json --language english --n 8
```

### Validation

```bash
cd subtask1
python validate_submission.py --subtask 1 --submission outputs/English_subtask1.json \
  --test_claims "../data/Test SubTask 1/subtask1_english_test.json" \
  --evidence_pool "../data/Test SubTask 1/evidence_pool_test.json"

python validate_submission.py --subtask 2 --submission ../subtask2/outputs/English_subtask2.json \
  --test_claims "../data/Test SubTask 2/subtask2_english_test.json"
```

Repeat both for Hindi, Bengali, and CodeMix before submitting.

## Handling Claims With No Retrievable Evidence

Because the task only allows `SUPPORTS`/`REFUTES` (no "not enough info" label), claims where the pipeline could not retrieve any relevant evidence are handled explicitly rather than silently guessed at or dropped:

- Such claims are written to `outputs/<Lang>_subtask2_needs_review.json` first.
- For final submission, unresolved no-evidence claims default to `Prediction: REFUTES`, with an `Evidence`/`Justification` that states plainly no evidence was retrievable — never a fabricated justification.
- Separately, a quality pass scans every real classification for cases where the justification step itself disagreed with or refused to justify the predicted label (`outputs/quality_flagged_for_requalify.json`). These get their `Justification` rewritten from their own retrieved evidence to give real context, keeping the original label. A small number of these (hate-speech/violence-adjacent claims where even the summarizer refused) have no usable evidence at all — those are explicitly marked as unverified rather than backed by fabricated evidence, and flagged for manual review.

## Final Submission Checklist

Per shared-task rules, the final zip should contain:

- All 8 prediction JSON files (`subtask1/outputs/*.json`, `subtask2/outputs/*.json`)
- All source code (`.py` files)
- `README.md`, `requirements.txt`, `IndicClaimVer_Final_Plan.md`

**Do NOT include:**
- `data/` (too large; provided by organizers)
- Large model weights (`finetuned_*/`, `*_checkpoints/`, `indices/*.faiss`) — link to the Hugging Face models instead
- Dev-only artifacts: `tmp_check_deps.py`, `tree.txt`, `__pycache__/`

Run `validate_submission.py` on all 8 files immediately before zipping — you get 3 submission attempts total via the official Google Form.

## Evaluation Metrics (dev-set tracking)

- Subtask 1 retrieval: Success@3, nDCG@3
- Subtask 1 & 2 veracity: macro F1-score (`SUPPORTS` vs. `REFUTES`)
<<<<<<< HEAD

## Citation

If you use this pipeline or the fine-tuned models, please cite the IndicClaimVer@FIRE-2026 shared task and link back to this repository and the model cards above.
=======
>>>>>>> 3f48aac96e77f0536fdf7ac0d9f7f2cc89a0ed56
