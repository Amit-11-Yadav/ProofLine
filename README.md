# IndicClaimVer

**Automated fact-checking for Indian-language claims — English, Hindi, Bengali, and Hinglish/CodeMix.**

IndicClaimVer takes a claim (a news headline, a social media post, a forwarded WhatsApp message) and tells you whether the available evidence **supports** or **refutes** it — along with a plain-language summary of the evidence and a justification for the verdict. It was originally built for the IndicClaimVer@FIRE-2026 shared task on multilingual claim verification, but the pipeline is fully self-contained and usable on its own, on any claim in one of the four supported languages.

---

## What it does

Given a claim like:

> "BJP releases fact sheet stating 17 crore vaccine doses given to Indians, only a third exported"

IndicClaimVer will:
1. Find the most relevant evidence for that claim — either from a fixed evidence pool (closed-domain) or by searching the open web (open-domain).
2. Summarize that evidence concisely.
3. Predict a veracity label: **SUPPORTS** or **REFUTES**.
4. Write a short justification explaining *why*, grounded in the retrieved evidence.

It works across four language settings: **English**, **Hindi**, **Bengali**, and **CodeMix** (Hindi-English mixed, written in Roman script — the way people actually text in India).

---

## How it works — two pipelines

### 1. Closed-domain pipeline (evidence pool retrieval)

Used when you already have a fixed corpus of evidence to check claims against.

```
claim ──▶ [FAISS vector search over evidence pool] ──▶ top-3 evidence passages
                        │
                        ▼
        [fine-tuned mDeBERTa classifier] ──▶ SUPPORTS / REFUTES
```

- **Retrieval:** Claims and evidence passages are embedded with a **LaBSE** (Language-agnostic BERT Sentence Embedding) model, fine-tuned on labeled training pairs so that a claim's embedding lands close to its true evidence in vector space. A **FAISS** index (inner-product search over normalized embeddings, i.e. cosine similarity) retrieves the top-3 most relevant passages per claim.
- **Classification:** The claim, paired with its retrieved evidence, is passed to a **mDeBERTa-v3-base-mnli-xnli** model fine-tuned on the task's labeled data to predict SUPPORTS/REFUTES.

This mode is fast, deterministic, and doesn't depend on external APIs — good for checking claims against a known, curated set of sources.

### 2. Open-domain pipeline (live web verification)

Used when you only have a claim and no fixed evidence corpus — the system has to go find evidence itself.

```
claim ──▶ [search: fact-check sites, news outlets, Wikipedia]
                        │
                        ▼
        [dedupe candidates by embedding similarity]
                        │
                        ▼
        [LLM: summarize retrieved passages into structured evidence]
                        │
                        ▼
        [classifier: SUPPORTS / REFUTES] + [LLM: justification]
```

- **Retrieval:** Domain-restricted search queries (prioritizing Indian fact-checking sites and reputable news outlets) plus the Wikipedia API pull in raw candidate passages. Near-duplicate passages are filtered out using embedding similarity.
- **Summarization & justification:** **Llama 4 Scout** (via Groq's API) is prompted to *only* summarize and justify from the retrieved passages — it isn't allowed to introduce facts that aren't grounded in what was actually retrieved.
- **Classification:** The same fine-tuned mDeBERTa classifier used in the closed-domain pipeline makes the final call.

This mode is what you'd use for real-world, ad hoc fact-checking, where there's no pre-existing evidence set — closer to how a human fact-checker actually works.

---

## Tech stack

| Component | What we used |
|---|---|
| Embeddings / retrieval | `sentence-transformers` (LaBSE), fine-tuned in-house |
| Vector search | FAISS (`faiss-cpu`), inner-product / cosine similarity |
| Veracity classifier | `mDeBERTa-v3-base-mnli-xnli`, fine-tuned on labeled train data |
| Evidence summarization & justification (open-domain) | Llama 4 Scout via Groq's API |
| Web/Wikipedia retrieval | Search API (Google Custom Search / Bing / Serper) + Wikipedia API |
| Core framework | Python, PyTorch, HuggingFace Transformers |

Everything is built on **pretrained** models, fine-tuned on the task's training data — nothing is trained from scratch, which keeps the setup accessible on a single free-tier GPU (e.g. Google Colab).

---

## Results

The fine-tuned classifier was evaluated on a held-out dev set of 1,134 labeled examples:

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| SUPPORTS | 0.92 | 0.92 | 0.92 | 741 |
| REFUTES | 0.85 | 0.85 | 0.85 | 393 |

**Macro-F1: 0.888** · **Accuracy: 0.90**

The gap between SUPPORTS and REFUTES performance largely tracks class imbalance in the dev set (741 vs. 393 examples) rather than a fundamental weakness in refuting claims.

---

## Getting started

### Requirements

```bash
python -m venv venv
source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

You'll also need:
- A free **Groq API key** ([console.groq.com](https://console.groq.com)) — for open-domain summarization/justification
- A **search API key** (Google Custom Search, Bing, or Serper) — for open-domain web retrieval
- A **HuggingFace token** — to download the mDeBERTa model

Set these as environment variables:
```bash
export GROQ_API_KEY=your_key
export SEARCH_API_KEY=your_key
export HF_TOKEN=your_token
```

A GPU is only needed for the fine-tuning steps (a free Colab GPU is enough). Everything else — inference, retrieval, validation — runs fine on CPU.

### Using the closed-domain pipeline

```bash
cd subtask1
python build_faiss_index.py          # build the vector index over your evidence pool
python finetune_retriever.py         # fine-tune LaBSE on your labeled claim/evidence pairs
python finetune_classifier.py        # fine-tune the mDeBERTa veracity classifier
python generate_subtask1_submission.py   # run the full pipeline on new claims
```

### Using the open-domain pipeline

```bash
cd subtask2
python generate_submission.py        # search → retrieve → summarize → classify → justify
```

Each script is modular, so you can swap in your own evidence pool, your own claims, or your own fine-tuning data — the pipeline isn't hard-wired to the original shared task's dataset.

---

## Repository structure

```
IndicClaimVer/
├── README.md
├── IndicClaimVer_Final_Plan.md    # detailed step-by-step build notes
├── requirements.txt
│
├── subtask1/                       # closed-domain: evidence-pool retrieval + classification
│   ├── build_faiss_index.py
│   ├── retriever.py
│   ├── finetune_retriever.py
│   ├── evaluate_retrieval.py
│   ├── finetune_classifier.py
│   ├── evaluate_classifier.py
│   └── generate_subtask1_submission.py
│
├── subtask2/                       # open-domain: live web retrieval + verification
│   ├── retrieval.py
│   └── generate_submission.py
│
└── tests/
    └── test_subtask2_utils.py
```

---

## Limitations

- Veracity prediction is binary (SUPPORTS/REFUTES) — it doesn't yet handle "insufficient evidence" or "partially true" cases.
- Open-domain retrieval quality depends on what the underlying search API surfaces; obscure or very recent claims may not have enough indexed coverage.
- The classifier was fine-tuned on a specific labeled dataset; performance on out-of-distribution claim styles (e.g. highly informal social media text) may vary.

## Acknowledgments

This project originated as a submission to the **IndicClaimVer@FIRE-2026** shared task on multilingual claim verification and evidence retrieval.

## License

MIT — see `LICENSE`.
