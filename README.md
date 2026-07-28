# IndicClaimVer@FIRE-2026 — Submission Pipeline

Our submission for the IndicClaimVer@FIRE-2026 shared task: claim verification and evidence retrieval across English, Hindi, Bengali, and CodeMix.

## Task Overview

- **Subtask 1 — Evidence Selection + Veracity Prediction (Closed Evidence):** given a claim and a fixed evidence pool, retrieve the top-3 most relevant evidence texts and predict `SUPPORTS`/`REFUTES`.
- **Subtask 2 — End-to-End Claim Verification (Open Evidence):** given only a claim, retrieve evidence from the open web, produce a structured evidence summary, a `SUPPORTS`/`REFUTES` prediction, and a justification.

No baseline system was provided by the organizers for either subtask — this pipeline is built from scratch.

**Label spec:** confirmed directly against the provided ground-truth data (`train_subtask1.json`, `dev_subtask1.json`, `dev_subtask2.json`) — every labeled example uses exactly `SUPPORTS` / `REFUTES`. There is no third "not enough info" label in this task.

## Approach

| Component | Approach |
|---|---|
| Subtask 1 retrieval | FAISS vector index over the evidence pool, using a fine-tuned LaBSE sentence embedding model |
| Subtask 1 & 2 veracity classification | mDeBERTa-v3-base-mnli-xnli, fine-tuned on the labeled training data (`SUPPORTS`/`REFUTES`) |
| Subtask 2 retrieval | Domain-restricted search API queries (Indian fact-check sites and news outlets) + Wikipedia API, followed by deduplication via embedding similarity |
| Subtask 2 evidence summarization & justification | **Local Ollama model** (`llama3.1:8b` by default), constrained to only summarize/justify from retrieved passages — no hosted API keys or rate limits |

All models are pretrained, then fine-tuned on the task's training data — nothing is trained from scratch.

## Repository Structure

```
IndicClaimVer@FIRE/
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
│   ├── __init__.py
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
├── data/                                # Dataset (provided by organizers, not committed)
│   ├── SubTask 1/
│   │   ├── train_subtask1.json          (4,536 items: ID, Text, Evidence, Label)
│   │   ├── dev_subtask1.json             (1,134 items: same format)
│   │   └── evidence_pool.json            (13,333 items: ID, Evidence)
│   ├── SubTask 2/
│   │   └── dev_subtask2.json             (631 items: ID, Text, Label)
│   ├── Test SubTask 1/
│   │   ├── subtask1_{english,hindi,bengali,codemix}_test.json
│   │   └── evidence_pool_test.json       (28,618 items: ID, evidence)
│   └── Test SubTask 2/
│       └── subtask2_{english,hindi,bengali,codemix}_test.json
│
└── tests/
    └── test_subtask2_utils.py
```

> **Note:** the train/dev evidence pool uses the key `"Evidence"` (capital E); the test evidence pool uses `"evidence"` (lowercase). `data_loader.py` handles this automatically.

## Setup

```bash
python -m venv venv
source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

A GPU is required for the fine-tuning steps (a free Google Colab GPU is sufficient). CPU is fine for data loading, inference, and validation.

You'll also need:

- **Ollama installed locally** ([ollama.com/download](https://ollama.com/download)), with a model pulled: `ollama pull llama3.1:8b`. Ollama serves on `http://localhost:11434` automatically — nothing else to start. Override via `OLLAMA_MODEL` / `OLLAMA_HOST` env vars.
- A **search API key** (`SERPER_API_KEY`) for Subtask 2 open-web retrieval.
- A **HuggingFace token** (`HF_TOKEN`) if you use gated models like mDeBERTa.

## Quick Start

### 0. Sanity Check

```bash
cd subtask1
python data_loader.py --data_root "../data"
```

### Subtask 1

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

(Repeat both for Hindi, Bengali, CodeMix.)

## Handling Claims With No Retrievable Evidence

Because the task only allows `SUPPORTS`/`REFUTES` (no "not enough info" label), claims where the pipeline could not retrieve any relevant evidence are handled explicitly rather than silently guessed at or dropped:

- Such claims are written to `outputs/<Lang>_subtask2_needs_review.json` first.
- For final submission, unresolved no-evidence claims default to `Prediction: REFUTES`, with an `Evidence`/`Justification` that states plainly no evidence was retrievable — never a fabricated justification.
- Separately, a quality pass scans every real classification for cases where the justification step itself disagreed with or refused to justify the predicted label (`outputs/quality_flagged_for_requalify.json`). These get their `Justification` rewritten from their own retrieved evidence to give real context, keeping the original label. A small number of these (hate-speech/violence-adjacent claims where even the summarizer refused) have no usable evidence at all — those are explicitly marked as unverified rather than backed by fabricated evidence, and flagged for manual review.

## Final Submission

Per shared-task rules, the final zip should contain:

- All 8 prediction JSON files (`subtask1/outputs/*.json`, `subtask2/outputs/*.json`)
- All source code (`.py` files)
- `README.md`, `requirements.txt`, `IndicClaimVer_Final_Plan.md`

Do NOT include:
- `data/` (too large; provided by organizers)
- Large model weights (`finetuned_*/`, `*_checkpoints/`, `indices/*.faiss`)
- Dev-only artifacts: `tmp_check_deps.py`, `tree.txt`, `__pycache__/`

Run `validate_submission.py` on all 8 files immediately before zipping — you get 3 submission attempts total via the official Google Form.

## Evaluation Metrics (for our own tracking on dev data)

- Subtask 1 retrieval: Success@3, nDCG@3
- Subtask 1 & 2 veracity: macro F1-score (`SUPPORTS` vs. `REFUTES`)
