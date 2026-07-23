# IndicClaimVer@FIRE-2026 — Final Project Plan

Each step below is written so it can be handed to someone else and completed without needing to ask clarifying questions. Every step lists: **Goal**, **Inputs**, **Outputs**, **Tools/Models**, **Detailed instructions**, and **Done when** (how to confirm the step is actually complete).

Dataset folder structure (already confirmed against the real files):
```
IndicClaimVer@FIRE/
  SubTask 1/
    train_subtask1.json         (4,536 items: ID, Text, Evidence, Label)
    dev_subtask1.json           (1,134 items: same format)
    evidence_pool.json          (13,333 items: ID, Evidence)   <- capital "Evidence"
  SubTask 2/
    dev_subtask2.json           (631 items: ID, Text, Label)
  Test SubTask 1/
    subtask1_english_test.json  (1,200 items: ID, Text)
    subtask1_hindi_test.json
    subtask1_bengali_test.json
    subtask1_codemix_test.json
    evidence_pool_test.json     (28,618 items: ID, evidence)   <- lowercase "evidence"
  Test SubTask 2/
    subtask2_english_test.json  (ID, Text)
    subtask2_hindi_test.json
    subtask2_bengali_test.json
    subtask2_codemix_test.json
```

---

## Step 1: Environment Setup — ✅ DONE

**Goal:** have a Python environment with all needed libraries installed.

**Files already delivered:** `requirements.txt`

**Instructions:**
```bash
python -m venv venv
source venv/bin/activate      # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```
GPU note: fine-tuning steps (4, 5) need a GPU. A free Google Colab GPU is sufficient. CPU-only will work for Steps 2, 3, and inference, just slower.

**Done when:** `pip install -r requirements.txt` completes with no errors, and `python -c "import torch; print(torch.cuda.is_available())"` prints `True` on whatever machine will run fine-tuning.

---

## Step 2: Data Loading & Validation Scripts — ✅ DONE

**Files already delivered:** `data_loader.py`, `validate_submission.py`

**What they do:** `data_loader.py` loads every file in the dataset into a consistent format and transparently handles the `Evidence`/`evidence` key-casing difference between the train/dev pool and the test pool. `validate_submission.py` checks a generated submission file against all the official rules (valid JSON, no duplicate/missing/unknown IDs, exact evidence-text match, valid labels, non-empty fields) before you submit.

**Done when:** running `python data_loader.py --data_root "IndicClaimVer@FIRE"` prints successful load counts matching the numbers in the folder structure above, with no errors.

---

## Step 3: Build a Vector Database for Subtask 1 Retrieval

**Goal:** turn the evidence pool into a searchable vector index, so that given a claim, you can quickly find the 3 most similar evidence texts.

**Inputs:** `evidence_pool.json` (for dev-time testing) and `evidence_pool_test.json` (for final test predictions) — loaded via `load_evidence_pool()` from Step 2.

**Outputs:** a saved FAISS index file per pool (e.g. `evidence_index_devtrain.faiss`, `evidence_index_test.faiss`) plus a saved mapping from index position → evidence ID/text.

**Tools/Models:** `faiss-cpu` (or `faiss-gpu` if available) Python library; a pretrained sentence embedding model to start with — `sentence-transformers/LaBSE` or `google/muril-base-cased` wrapped via `sentence-transformers`.

**Detailed instructions:**
1. Install FAISS: `pip install faiss-cpu`
2. Load the evidence pool using `load_evidence_pool()`.
3. Load the embedding model: `from sentence_transformers import SentenceTransformer; model = SentenceTransformer("sentence-transformers/LaBSE")`
4. Encode all evidence texts in batches: `embeddings = model.encode(list_of_evidence_texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)`
5. Build a FAISS index: since embeddings are normalized, use inner-product search (`faiss.IndexFlatIP`) which is equivalent to cosine similarity:
   ```python
   import faiss
   index = faiss.IndexFlatIP(embeddings.shape[1])
   index.add(embeddings)
   faiss.write_index(index, "evidence_index_devtrain.faiss")
   ```
6. Save the position → (evidence ID, evidence text) mapping alongside it (e.g. as a JSON or pickle file) so search results can be traced back to real evidence entries.
7. Write a `search(claim_text, index, id_map, k=3)` function: embed the claim the same way, call `index.search(claim_embedding, k)`, map the returned positions back to evidence IDs/texts.
8. Repeat steps 2–7 separately for `evidence_pool_test.json` to build the test-time index.

**Done when:** calling `search()` on a claim from `dev_subtask1.json` returns 3 evidence texts, and manually checking a handful of examples shows the results are at least topically related to the claim (a formal accuracy check happens in Step 3b below).

---

## Step 3b: Evaluate the Retrieval Baseline

**Goal:** get a Success@3 / nDCG@3 number on `dev_subtask1.json` before improving anything, so you know if later changes (like fine-tuning) actually help.

**Inputs:** `dev_subtask1.json` (has the one gold evidence text per claim), the dev/train FAISS index from Step 3.

**Outputs:** a printed or logged Success@3 and nDCG@3 score.

**Detailed instructions:**
1. For each claim in `dev_subtask1.json`, run `search()` to get top-3 evidence texts.
2. **Success@3** = fraction of claims where the known gold evidence text appears anywhere in the top-3 results.
3. **nDCG@3** = for each claim, if the gold evidence is at rank 1, 2, or 3, score is `1/log2(rank+1)`; if not in top-3, score is 0. Average this across all claims.
4. Print both numbers.

**Done when:** you have a baseline number recorded (e.g. "Success@3 = 0.61, nDCG@3 = 0.54") to compare against after fine-tuning in Step 4.

---

## Step 4: Fine-Tune the Embedding Model

**Goal:** improve retrieval accuracy by adapting the embedding model specifically to this claim/evidence style, using the labeled training pairs.

**Inputs:** `train_subtask1.json` (claim + gold evidence pairs).

**Outputs:** a fine-tuned embedding model saved to disk (e.g. `finetuned_labse_retriever/`).

**Tools/Models:** `sentence-transformers` training utilities, specifically `MultipleNegativesRankingLoss` (a standard, well-documented contrastive loss for exactly this "given a query, pull its correct match closer" setup).

**Detailed instructions:**
1. Build training examples: for each row in `train_subtask1.json`, create an `InputExample(texts=[claim_text, gold_evidence_text])`.
2. Set up the loss and dataloader:
   ```python
   from sentence_transformers import losses, InputExample
   from torch.utils.data import DataLoader
   train_examples = [InputExample(texts=[row["text"], row["gold_evidence"]]) for row in train1]
   train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
   train_loss = losses.MultipleNegativesRankingLoss(model)
   ```
3. Fine-tune: `model.fit(train_objectives=[(train_dataloader, train_loss)], epochs=3, warmup_steps=100, output_path="finetuned_labse_retriever")`
4. Rebuild the FAISS index (Step 3) using this fine-tuned model instead of the base model.
5. Re-run Step 3b's evaluation on `dev_subtask1.json` and compare Success@3/nDCG@3 to the baseline.

**Done when:** the fine-tuned model's Success@3/nDCG@3 on dev is equal to or better than the baseline from Step 3b. (If it's worse, something went wrong — check the training loss went down during `model.fit()`, and that training examples were built correctly.)

---

## Step 5: Fine-Tune the Veracity Classifier

**Goal:** predict SUPPORTS/REFUTES given a (claim, evidence) pair, tuned specifically to this dataset's labeling style.

**Inputs:** `train_subtask1.json` (claim, gold evidence, label triples).

**Outputs:** a fine-tuned classification model saved to disk (e.g. `finetuned_mdeberta_classifier/`).

**Tools/Models:** `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` as the starting checkpoint, `transformers` library's `Trainer` API.

**Detailed instructions:**
1. Load the base model and tokenizer with a 2-label classification head:
   ```python
   from transformers import AutoTokenizer, AutoModelForSequenceClassification
   tokenizer = AutoTokenizer.from_pretrained("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
   model = AutoModelForSequenceClassification.from_pretrained(
       "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", num_labels=2, ignore_mismatched_sizes=True
   )
   ```
2. Map labels to integers: `{"SUPPORTS": 0, "REFUTES": 1}` (keep this mapping written down somewhere, you'll need it again at inference time).
3. Tokenize each training example as a pair: `tokenizer(claim_text, gold_evidence_text, truncation=True, padding="max_length", max_length=256)`.
4. Build a small PyTorch `Dataset` wrapping the tokenized inputs + labels.
5. Fine-tune using `transformers.Trainer` with a `TrainingArguments` object — 3-4 epochs, batch size 8-16 (adjust down if you hit GPU memory errors), learning rate around 2e-5 is a reasonable default for this model size.
6. Save the model: `trainer.save_model("finetuned_mdeberta_classifier")`.
7. Evaluate on `dev_subtask1.json`: run the fine-tuned model on each (claim, gold evidence) pair, compute macro-F1 against the true labels.

**Done when:** macro-F1 on `dev_subtask1.json` is recorded and is meaningfully above what a zero-shot (non-fine-tuned) run of the same base model gets — confirming fine-tuning helped.

---

## Step 6: Generate Subtask 1 Submission Files

**Goal:** produce the 4 required JSON files for Subtask 1.

**Inputs:** the 4 test claim files, `evidence_pool_test.json`, the fine-tuned retriever (Step 4) and classifier (Step 5).

**Outputs:** `English_subtask1.json`, `Hindi_subtask1.json`, `Bengali_subtask1.json`, `CodeMix_subtask1.json`.

**Detailed instructions:**
1. For each language's test file, load claims with `load_claims_only()`.
2. For each claim: run the Step 3 `search()` function (using the fine-tuned retriever + test FAISS index) to get top-3 evidence texts.
3. Run the fine-tuned classifier (Step 5) on (claim, top-1 evidence) — or, better, on (claim, concatenation of all 3 evidence texts) — to get a SUPPORTS/REFUTES prediction. Map the integer label back to the string using the same mapping from Step 5.
4. Assemble each entry as `{"ID": ..., "top_3_evidence": [...], "Prediction": ...}`.
5. Write out the JSON array with `json.dump(data, f, ensure_ascii=False)` (important: `ensure_ascii=False` keeps Hindi/Bengali text readable instead of escaping it).

**Done when:** running `validate_submission.py --subtask 1` on each of the 4 output files prints "passed all checks" with zero errors.

---

## Step 7: Build the Subtask 2 Retrieval Pipeline

**Goal:** given only a claim, retrieve relevant evidence from the open web — specifically biased toward Indian fact-check sites, major news outlets, and Wikipedia.

**Inputs:** claim text.

**Outputs:** a list of deduplicated candidate passages/snippets per claim, ready for summarization in Step 8.

**Tools/Models:** a search API (Google Custom Search API, Bing Search API, or Serper.dev — pick one you can get a free/cheap key for), Wikipedia API, `sentence-transformers` (reuse the Step 4 embedding model) for deduplication.

**Detailed instructions:**
1. **Query construction:** use the claim text directly as the search query. For very long claims, optionally extract the key subject/action first (can use a simple LLM prompt: "extract the core factual assertion from this claim in one short phrase").
2. **Domain-restricted search:** query the search API with a domain allow-list appended, e.g. `(query) (site:boomlive.in OR site:altnews.in OR site:pib.gov.in OR site:factchecker.in OR site:indiatoday.in OR site:aajtak.in OR site:anandabazar.com OR site:bartamanpatrika.com)` — adjust the exact list based on claim language (use Bengali-language sites for Bengali claims, etc.).
3. **Wikipedia:** separately query the Wikipedia API (`https://en.wikipedia.org/w/api.php` or the Hindi/Bengali-language equivalents) for the claim's key entities/topic, and pull the summary/intro section of the top matching page.
4. **Fetch full text:** for each search result URL, fetch the page and extract the main text (strip HTML/ads/navigation — a library like `trafilatura` or `newspaper3k` handles this well).
5. **Deduplicate:** embed each retrieved passage (reuse the Step 4 fine-tuned embedding model), and drop any passage whose cosine similarity to an already-kept passage exceeds a threshold (e.g. 0.92) — this removes near-duplicate content from multiple sites reporting the same thing verbatim.
6. Return the deduplicated list of passages (cap at, say, top 5-8 passages per claim to keep the next step manageable).

**Done when:** running this pipeline on 10 sample claims from `dev_subtask2.json` returns non-empty, topically relevant passages for at least 8 of the 10 (manual spot-check), with no obvious duplicate passages in the output.

---

## Step 8: Summarize Evidence for Subtask 2

**Goal:** turn the retrieved passages into the required 100-150 word structured evidence summary, grounded only in the retrieved text.

**Inputs:** the deduplicated passages from Step 7, for one claim.

**Outputs:** one evidence summary string per claim.

**Tools/Models:** Llama 4 Scout via Groq's free API.

**Detailed instructions:**
1. Get a free Groq API key from console.groq.com.
2. Build a prompt template like:
   > "You are summarizing evidence to help verify a claim. Claim: {claim_text}. Below are passages retrieved from the web. Summarize ONLY the information in these passages that is relevant to the claim, in 100-150 words. Do not add any information not present in the passages. Passages: {joined_passages}"
3. Call the Groq API (OpenAI-compatible endpoint, model name `meta-llama/llama-4-scout-17b-16e-instruct` or the current Groq model ID for it — check Groq's docs for the exact string, these are occasionally renamed) with this prompt.
4. Store the returned summary text.
5. Add a basic word-count check; if wildly outside 100-150 words, you can re-prompt with a stricter instruction, but don't over-engineer this — a little flexibility is fine.

**Done when:** running this on 5 sample claims produces summaries that are clearly derived from the passages (spot-check for hallucinated facts not present in the source passages).

---

## Step 9: Classify + Justify for Subtask 2

**Goal:** produce the SUPPORTS/REFUTES label and the 100-120 word justification.

**Inputs:** claim text + the Step 8 evidence summary.

**Outputs:** one label + one justification string per claim.

**Detailed instructions:**
1. **Classification:** reuse the Step 5 fine-tuned classifier — run it on (claim, evidence summary) exactly as you did in Step 6. (There's no separate Subtask-2-specific evidence to fine-tune a new classifier on, so reusing the Subtask 1 model is the correct move here.)
2. **Justification:** prompt Llama 4 Scout again:
   > "Claim: {claim_text}. Evidence: {evidence_summary}. Predicted label: {SUPPORTS or REFUTES}. Write a 100-120 word justification for this label, based only on the evidence above."
3. Store both outputs.

**Done when:** running on `dev_subtask2.json` and comparing predicted labels to the known labels in that file gives a macro-F1 you're satisfied with, and 5 spot-checked justifications read coherently and match the evidence given.

---

## Step 10: Generate Subtask 2 Submission Files

**Goal:** produce the 4 required JSON files for Subtask 2.

**Inputs:** the 4 test claim files, Steps 7–9 pipeline.

**Outputs:** `English_subtask2.json`, `Hindi_subtask2.json`, `Bengali_subtask2.json`, `CodeMix_subtask2.json`.

**Detailed instructions:**
1. For each language's test file, load claims with `load_claims_only()`.
2. Run Steps 7 → 8 → 9 for each claim.
3. Assemble each entry as `{"ID": ..., "Evidence": ..., "Prediction": ..., "Justification": ...}`.
4. Write out with `json.dump(data, f, ensure_ascii=False)`.

**Done when:** running `validate_submission.py --subtask 2` on each of the 4 output files prints "passed all checks" with zero (hard) errors — word-count warnings are fine to leave as-is if only slightly outside 100-120.

---

## Step 11: Package and Submit

**Goal:** produce the final `TeamName.zip` and submit it.

**Inputs:** all 8 validated JSON prediction files, all Python source code used.

**Detailed instructions:**
1. Organize a folder structure, e.g.:
   ```
   TeamName/
     subtask1/
       English_subtask1.json, Hindi_subtask1.json, Bengali_subtask1.json, CodeMix_subtask1.json
       retrieval.py, classify.py, generate_submission.py  (Subtask 1 source code)
     subtask2/
       English_subtask2.json, Hindi_subtask2.json, Bengali_subtask2.json, CodeMix_subtask2.json
       retrieval.py, summarize.py, classify_justify.py, generate_submission.py  (Subtask 2 source code)
   ```
2. Zip the whole `TeamName` folder as `TeamName.zip`.
3. Submit through the official Google Form (never email or any other channel).
4. Keep in mind: only 3 submission attempts total — do a final `validate_submission.py` pass on all 8 files immediately before zipping, so you don't burn an attempt on a formatting issue.

**Done when:** the ZIP is submitted through the form and you've kept a local copy of exactly what was submitted, in case you need to compare against a second attempt later.

---

## Overall build order (recap)

1. ✅ Step 1 — Environment
2. ✅ Step 2 — Data loading/validation
3. Step 3 — Vector DB + retrieval baseline (3b)
4. Step 4 — Fine-tune retriever
5. Step 5 — Fine-tune classifier
6. Step 6 — Subtask 1 submission files
7. Step 7 — Subtask 2 retrieval (search API + Wikipedia + dedup)
8. Step 8 — Subtask 2 summarization
9. Step 9 — Subtask 2 classification + justification
10. Step 10 — Subtask 2 submission files
11. Step 11 — Package and submit
