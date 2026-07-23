# IndicClaimVer@FIRE-2026 — Submission Pipeline

Our submission for the IndicClaimVer@FIRE-2026 shared task: claim verification and evidence retrieval across English, Hindi, Bengali, and CodeMix.

## Task Overview

- **Subtask 1 — Evidence Selection + Veracity Prediction (Closed Evidence):** given a claim and a fixed evidence pool, retrieve the top-3 most relevant evidence texts and predict SUPPORTS/REFUTES.
- **Subtask 2 — End-to-End Claim Verification (Open Evidence):** given only a claim, retrieve evidence from the open web, produce a structured evidence summary, a SUPPORTS/REFUTES prediction, and a justification.

No baseline system was provided by the organizers for either subtask — this pipeline is built from scratch.

## Approach

| Component | Approach |
|---|---|
| Subtask 1 retrieval | FAISS vector index over the evidence pool, using a fine-tuned LaBSE/MuRIL sentence embedding model |
| Subtask 1 & 2 veracity classification | mDeBERTa-v3-base-mnli-xnli, fine-tuned on the labeled training data (SUPPORTS/REFUTES) |
| Subtask 2 retrieval | Domain-restricted search API queries (Indian fact-check sites and news outlets) + Wikipedia API, followed by deduplication via embedding similarity |
| Subtask 2 evidence summarization & justification | Llama 4 Scout (via Groq's free API), constrained to only summarize/justify from retrieved passages |

All models are pretrained, then fine-tuned on the task's training data — nothing is trained from scratch.

## Repository Structure

```
IndicClaimVer@FIRE/
├── README.md                          # This file
├── IndicClaimVer_Final_Plan.md        # Detailed step-by-step implementation plan
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore rules
│
├── data_loader.py                     # Core utility to load & validate all dataset files
├── validate_submission.py             # Validator for submission JSON files
│
├── subtask1/                          # Subtask 1: Closed-domain retrieval + veracity prediction
│   ├── build_faiss_index.py           # Build FAISS vector index from evidence pool
│   ├── retriever.py                   # Utility functions for embedding & retrieval
│   ├── finetune_retriever.py          # Fine-tune LaBSE embedding model on train data
│   ├── evaluate_retrieval.py          # Evaluate retrieval (Success@3, nDCG@3) on dev set
│   │
│   ├── finetune_classifier.py         # Fine-tune mDeBERTa classifier (SUPPORTS/REFUTES)
│   ├── evaluate_classifier.py         # Evaluate classifier (F1, accuracy) on dev set
│   │
│   ├── generate_subtask1_submission.py # Generate all 4 language test predictions
│   │
│   ├── English_subtask1.json          # Submission: English test predictions
│   ├── Hindi_subtask1.json            # Submission: Hindi test predictions
│   ├── Bengali_subtask1.json          # Submission: Bengali test predictions
│   ├── CodeMix_subtask1.json          # Submission: CodeMix test predictions
│   │
│   ├── finetuned_labse_retriever/     # Saved fine-tuned embedding model
│   ├── finetuned_mdeberta_classifier/ # Saved fine-tuned classifier model
│   ├── finetuned_mdeberta_classifier_checkpoints/  # Training checkpoints
│   └── indices/                       # FAISS indices & position maps
│       ├── devtrain.faiss, devtrain_ids.json, devtrain_texts.json
│       ├── devtrain_finetuned.faiss, devtrain_finetuned_ids.json, devtrain_finetuned_texts.json
│       ├── test.faiss, test_ids.json, test_texts.json
│       └── test_finetuned.faiss, test_finetuned_ids.json, test_finetuned_texts.json
│
├── subtask2/                          # Subtask 2: Open-domain retrieval + summarization + veracity
│   ├── retrieval.py                   # Domain-restricted search + Wikipedia API + deduplication
│   ├── generate_submission.py         # Orchestrate retrieval → summarization → classification → justification
│   │
│   ├── English_subtask2.json          # Submission: English test predictions
│   ├── Hindi_subtask2.json            # Submission: Hindi test predictions
│   ├── Bengali_subtask2.json          # Submission: Bengali test predictions
│   └── CodeMix_subtask2.json          # Submission: CodeMix test predictions
│
├── data/                              # Dataset (not in git, provided separately)
│   ├── SubTask 1/
│   │   ├── train_subtask1.json        (4,536 items)
│   │   ├── dev_subtask1.json          (1,134 items)
│   │   └── evidence_pool.json         (13,333 items)
│   ├── SubTask 2/
│   │   └── dev_subtask2.json          (631 items)
│   ├── Test SubTask 1/
│   │   ├── subtask1_{english,hindi,bengali,codemix}_test.json
│   │   └── evidence_pool_test.json    (28,618 items)
│   └── Test SubTask 2/
│       └── subtask2_{english,hindi,bengali,codemix}_test.json
│
├── tests/                             # Test utilities
│   └── test_subtask2_utils.py
│
└── checkpoints/                       # Training checkpoints & artifacts
```

## Dataset

Provided by the organizers, not included in this repo. Expected folder layout:

```
IndicClaimVer@FIRE/
  SubTask 1/
    train_subtask1.json         (4,536 items: ID, Text, Evidence, Label)
    dev_subtask1.json           (1,134 items: same format)
    evidence_pool.json          (13,333 items: ID, Evidence)
  SubTask 2/
    dev_subtask2.json           (631 items: ID, Text, Label)
  Test SubTask 1/
    subtask1_{english,hindi,bengali,codemix}_test.json  (ID, Text)
    evidence_pool_test.json     (28,618 items: ID, evidence)
  Test SubTask 2/
    subtask2_{english,hindi,bengali,codemix}_test.json  (ID, Text)
```

**Note:** the train/dev evidence pool uses the key `"Evidence"` (capital E); the test evidence pool uses `"evidence"` (lowercase). `data_loader.py` handles this automatically.

## Setup

```bash
python -m venv venv
source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

A GPU is required for the fine-tuning steps (a free Google Colab GPU is sufficient). CPU is fine for data loading, inference, and validation.

You'll also need:
- A free **Groq API key** (console.groq.com) for Subtask 2 summarization/justification
- A **search API key** (Google Custom Search, Bing, or Serper) for Subtask 2 open-web retrieval
- **HuggingFace token** (to download gated models like mDeBERTa)

## Quick Start / Running the Pipeline

### 0. Sanity Check
```bash
python data_loader.py --data_root "IndicClaimVer@FIRE"
```
Should load all files with counts matching the plan. Fix any errors before proceeding.

### Subtask 1: Closed-Domain Retrieval + Veracity

1. **Build FAISS indices** (from evidence pools):
   ```bash
   cd subtask1
   python build_faiss_index.py
   ```
   Creates `indices/devtrain.faiss` and `indices/test.faiss` with the base LaBSE model.

2. **Evaluate retrieval baseline** (Success@3, nDCG@3 on dev set):
   ```bash
   python evaluate_retrieval.py --index_type base
   ```
   Record the baseline numbers.

3. **Fine-tune the embedding model** (sentence-transformers LaBSE on train_subtask1.json):
   ```bash
   python finetune_retriever.py
   ```
   Saves to `finetuned_labse_retriever/`. Rebuilds indices automatically.

4. **Evaluate fine-tuned retrieval**:
   ```bash
   python evaluate_retrieval.py --index_type finetuned
   ```
   Should show improvement over baseline.

5. **Fine-tune the classifier** (mDeBERTa on SUPPORTS/REFUTES pairs):
   ```bash
   python finetune_classifier.py
   ```
   Saves to `finetuned_mdeberta_classifier/`.

6. **Evaluate fine-tuned classifier** (F1, accuracy on dev set):
   ```bash
   python evaluate_classifier.py
   ```

7. **Generate test predictions** (all 4 languages):
   ```bash
   python generate_subtask1_submission.py
   ```
   Produces `English_subtask1.json`, `Hindi_subtask1.json`, `Bengali_subtask1.json`, `CodeMix_subtask1.json`.

8. **Validate submissions**:
   ```bash
   cd ..
   python validate_submission.py --subtask 1 --submission subtask1/English_subtask1.json \
     --test_claims "IndicClaimVer@FIRE/Test SubTask 1/subtask1_english_test.json" \
     --evidence_pool "IndicClaimVer@FIRE/Test SubTask 1/evidence_pool_test.json"
   ```
   (Repeat for Hindi, Bengali, CodeMix.)

### Subtask 2: Open-Domain Retrieval + Summarization + Veracity

Prerequisites:
- Export `GROQ_API_KEY` and `SEARCH_API_KEY` environment variables
- Fine-tuned Subtask 1 classifier from above (reused for veracity step)

1. **Generate test predictions** (runs full pipeline: search → retrieval → summarization → classification → justification):
   ```bash
   cd subtask2
   python generate_submission.py
   ```
   Produces `English_subtask2.json`, `Hindi_subtask2.json`, `Bengali_subtask2.json`, `CodeMix_subtask2.json`.

2. **Validate submissions**:
   ```bash
   cd ..
   python validate_submission.py --subtask 2 --submission subtask2/English_subtask2.json \
     --test_claims "IndicClaimVer@FIRE/Test SubTask 2/subtask2_english_test.json"
   ```
   (Repeat for Hindi, Bengali, CodeMix.)

### Final Submission

After validation, create `IndicClaimVer@FIRE.zip` containing:
- All 8 prediction JSON files (`subtask1/*.json`, `subtask2/*.json`)
- All source code (`.py` files, model definitions)
- `README.md`, `requirements.txt`, `IndicClaimVer_Final_Plan.md`
- `.gitignore` (to show reproducibility)

Do NOT include:
- `data/` (too large; provided by organizers)
- Large model weights in `checkpoints/`, `finetuned_*/` (exceeds zip size limit)

Upload via the official Google Form (max 3 submissions).

## Key Design Decisions

- **FAISS Inner-Product Search:** Embeddings are normalized, so inner-product similarity ≡ cosine similarity (faster).
- **Evidence Key Handling:** `data_loader.py` transparently handles the `"Evidence"` vs `"evidence"` key difference between train/dev and test pools.
- **Label Mapping:** SUPPORTS → 0, REFUTES → 1 (keep this consistent across all classifier scripts).
- **Multilingual Support:** All scripts iterate over all 4 language variants; no special language-specific handling needed due to multilingual pretrained models (LaBSE, mDeBERTa).
- **Groq API for Subtask 2:** Free tier is sufficient for testing; production may need rate-limit handling.

## Status Tracking

- ✅ Step 1: Environment setup (`requirements.txt` ready)
- ✅ Step 2: Data loading & validation (`data_loader.py`, `validate_submission.py` implemented)
- ✅ Step 3: Retrieval index building (`build_faiss_index.py` implemented)
- ✅ Step 3b: Retrieval evaluation (`evaluate_retrieval.py` implemented)
- ✅ Step 4: Retriever fine-tuning (`finetune_retriever.py` implemented)
- ✅ Step 5: Classifier fine-tuning (`finetune_classifier.py` implemented)
- ✅ Step 6: Subtask 1 submission generation (`generate_subtask1_submission.py` implemented)
- ⏳ Step 7: Subtask 2 retrieval pipeline (`subtask2/retrieval.py` in progress)
- ⏳ Step 8: Subtask 2 end-to-end pipeline (`subtask2/generate_submission.py` in progress)

## Troubleshooting

**FAISS build fails:** Ensure `faiss-cpu` or `faiss-gpu` is installed. On Windows, `faiss-cpu` is recommended unless you have an NVIDIA GPU.

**Out of memory during fine-tuning:** Reduce `batch_size` in the training script (e.g., 8 instead of 16) or use gradient accumulation.

**HuggingFace model download fails:** Export `HF_TOKEN=your_token` and ensure your token has access to gated models like `mDeBERTa`.

**Evidence mismatch errors in validation:** Verify that the exact evidence text from `evidence_pool.json` appears in your submission; use `validate_submission.py` to identify mismatches.

Full step-by-step details for each stage are in `IndicClaimVer_Final_Plan.md`.

## Submission

All 8 prediction files + full source code, zipped as `TeamName.zip`, submitted via the official Google Form. Maximum 3 submission attempts — every file is run through `validate_submission.py` before zipping.

## Evaluation Metrics (for our own tracking on dev data)

- Subtask 1 retrieval: Success@3, nDCG@3
- Subtask 1 & 2 veracity: macro F1-score (SUPPORTS vs. REFUTES)
