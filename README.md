# IndicClaimVer@FIRE-2026

This repository contains a submission pipeline for the IndicClaimVer@FIRE shared task, covering multilingual claim verification and evidence retrieval for English, Hindi, Bengali, and CodeMix.

## Project goal

The project has two main subtasks:

- Subtask 1: closed-evidence claim verification, where a claim is matched against a fixed evidence pool and classified as SUPPORTS or REFUTES.
- Subtask 2: open-evidence claim verification, where evidence is retrieved from the web, summarized, and then used for veracity prediction.

## Approach

- Subtask 1 retrieval uses FAISS over multilingual sentence embeddings.
- Subtask 1 and Subtask 2 veracity prediction use fine-tuned multilingual transformer models.
- Subtask 2 retrieval combines search APIs with web-derived evidence and deduplication via embedding similarity.
- Subtask 2 summarization and justification use an LLM-style API constrained to the retrieved material.

## Repository structure

```text
IndicClaimVer@FIRE/
├── README.md
├── IndicClaimVer_Final_Plan.md
├── requirements.txt
├── .gitignore
├── tmp_check_deps.py
├── tree.txt
├── subtask1/
│   ├── build_faiss_index.py
│   ├── data_loader.py
│   ├── evaluate_classifier.py
│   ├── evaluate_retrieval.py
│   ├── finetune_classifier.py
│   ├── finetune_retriever.py
│   ├── generate_subtask1_submission.py
│   ├── retriever.py
│   ├── validate_submission.py
│   ├── outputs/
│   ├── finetuned_labse_retriever/
│   ├── finetuned_mdeberta_classifier/
│   ├── finetuned_mdeberta_classifier_checkpoints/
│   └── indices/
├── subtask2/
│   ├── __init__.py
│   ├── classify.py
│   ├── generate_submission.py
│   ├── retrieval.py
│   ├── summarize.py
│   └── *.json submission files
├── data/
├── checkpoints/
└── tests/
```

> The dataset files are provided externally and are not committed to the repository. Large model artifacts and index files are kept local and excluded from git.

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

You will also need:

- a local Ollama installation for Subtask 2 summarization/justification, or another compatible local LLM serving endpoint
- a search API key for open-web retrieval (SERPER_API_KEY)
- a Hugging Face token for gated model access if you use private transformer models

## Quick start

### Sanity check

```bash
cd subtask1
python data_loader.py --data_root "../IndicClaimVer@FIRE"
```

### Subtask 1

```bash
cd subtask1
python build_faiss_index.py
python evaluate_retrieval.py --index_type base
python finetune_retriever.py
python evaluate_retrieval.py --index_type finetuned
python finetune_classifier.py
python evaluate_classifier.py
python generate_subtask1_submission.py
```

### Subtask 2

```bash
cd subtask2
python generate_submission.py
```

### Validation

Use the validator from the Subtask 1 folder to validate generated submissions:

```bash
cd subtask1
python validate_submission.py --subtask 1 --submission outputs/English_subtask1.json --test_claims "../IndicClaimVer@FIRE/Test SubTask 1/subtask1_english_test.json" --evidence_pool "../IndicClaimVer@FIRE/Test SubTask 1/evidence_pool_test.json"
```

## Notes

- The repository is organized around the actual local layout of the current project rather than an idealized folder structure.
- Commands are written to be run from the relevant subfolder where the scripts live.
- This README is intended to be a practical project overview for reproduction and submission preparation.
