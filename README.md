# Live Claim Verifier

A multilingual fact-checking pipeline for checking one claim against current web evidence. The system searches the live web, fetches and ranks relevant passages, and sends those passages directly to the trained local classifier. Ollama is optional and is only used for an explicitly requested CLI justification.

## Why Proofline

- **Evidence, not just a verdict:** Each check presents an evidence summary and links to the sources behind the decision, so users can inspect what informed the result.
- **Built for multilingual India:** Verify claims in English, Hindi, Bengali, and English-Hindi code-mixed (Hinglish) text.
- **Voice-first accessibility:** Speak a claim instead of typing it, then listen to the verification result. ElevenLabs speech-to-text and text-to-speech make voice interaction available to people who prefer speaking or have difficulty typing or reading.

## Verdicts

The public result has exactly one of these verdicts:

- `true`: evidence supports the claim and classifier confidence is above the threshold.
- `false`: evidence contradicts the claim and classifier confidence is above the threshold.
- `needs_review`: evidence is missing, irrelevant, the classifier is uncertain, or its label is unknown.

The local classifier uses its support score to choose `true`, `false`, or
`needs_review`. The displayed confidence is the model score, not a calibrated
probability.

## Pipeline

```text
claim
  -> query generation
  -> Serper web search + Wikipedia
  -> page extraction and snippet fallback
  -> embedding deduplication and relevance ranking
  -> trained claim/evidence classifier
  -> true | false | needs_review
```

The system never turns missing evidence into a confident verdict.

## Setup

Create or activate the environment used by the project, then install the
dependencies:

```powershell
conda activate indicclaimver
pip install -r requirements.txt
```

Ollama is optional. Install it and pull a model only if you need the optional
CLI justification:

```powershell
ollama pull llama3.1:8b
```

Copy `.env.example` to `.env` in the repository root and put the Serper key
there. Predictions come from local retrieval and the trained classifier; the
summary LLM is not called during normal verification. The `.env` file is
ignored by Git. Never put real keys in `.env.example`.

Ollama normally serves at `http://localhost:11434`. The following variables
are optional:

| Variable | Default | Purpose |
|---|---|---|
| `SERPER_API_KEY` | none | Serper live-search key |
| `OLLAMA_MODEL` | `llama3.1:8b` | Optional model for CLI justifications |
| `OLLAMA_HOST` | `http://localhost:11434` | Optional Ollama server URL |
| `ELEVENLABS_API_KEY` | none | ElevenLabs API key for speech-to-text and text-to-speech |
| `ELEVENLABS_TTS_VOICE_ID` | `JBFqnCBsd6RMkjVDRZzb` | Optional ElevenLabs voice ID for spoken results |
| `FACTCHECK_CLASSIFIER_MODEL` | local trained classifier | Classifier directory or Hugging Face model |
| `FACTCHECK_RERANK_MODEL` | local trained retriever when available | Passage ranking model |

Voice features are optional and require `ELEVENLABS_API_KEY` in the backend
environment. Keep this key server-side; never expose it in frontend code or a
`VITE_` variable. The text-to-speech voice can be changed with
`ELEVENLABS_TTS_VOICE_ID`.

The default local model paths are retained for compatibility with the trained
artifacts in this repository. Set the two `FACTCHECK_*_MODEL` variables when
moving the models to a new deployment directory.

## Run One Claim

From the repository root:

```powershell
python -m factcheck `
  --claim "India won the 2024 T20 World Cup" `
  --language english `
  --output result.json
```

The command runs local retrieval and trained classifier inference directly on
the retrieved source passages. It returns the local `verdict`, confidence,
evidence, sources, and stage timings. `--output` saves the same JSON to a file
while it is also printed to the console.

Add `--with-justification` only when you want an additional Ollama-generated
prose explanation. Normal verification does not call Ollama.

## Frontend and API

The React/Vite frontend is in `frontend/`; the FastAPI backend entrypoint is
`backend/main.py` and serves the verifier API implemented in
`factcheck/api.py`. The UI submits to `/api/check-claim` with the claim,
language, and optional explanation flag. The API also exposes `/api/verify`
for direct clients and accepts either `with_justification` or
`include_justification`.

For local development, copy `.env.example` to `.env` in the repository root and
enter your Serper key there. In PowerShell:

```powershell
Copy-Item .env.example .env
notepad .env
```

Fill `SERPER_API_KEY` in Notepad, save, and close it.
Keep `FACTCHECK_API_KEY` blank locally. The backend loads `.env` at startup, so
stop and restart Uvicorn after changing it. Keep `.env` private and never
commit it. Because the API binds to localhost, no internal API key is needed:

```powershell
# Terminal 1: API
conda run -n indicclaimver uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2: frontend
cd frontend
npm ci
npm run dev
```

For production on Render, the Blueprint deploys a public Caddy service and a
private FastAPI service. Caddy serves the frontend, routes `/api/*`, and
injects the API key server-side. See [DEPLOY_RENDER.md](DEPLOY_RENDER.md) for
setup and required environment variables.

The command prints a result like:

```json
{
  "claim": "India won the 2024 T20 World Cup",
  "language": "english",
  "verdict": "true",
  "confidence": 0.93,
  "evidence": "...",
  "sources": [
    {"title": "Source title", "url": "https://example.com/article"}
  ],
  "justification": "..."
}
```

Supported languages are `english`, `hindi`, `bengali`, and `codemix`.

A claim that does not meet the evidence or confidence requirements returns
`"verdict": "needs_review"` and a `reason`, such as
`no_relevant_evidence` or `confidence_below_threshold`.

## Published Models and Dev Results
The fine-tuned models are published on Hugging Face:
| Model | Use in this project | Hugging Face repository |
|---|---|---|
| LaBSE retriever | Ranks and deduplicates retrieved evidence passages | [harshdevjha/indicclaimver-labse-retriever](https://huggingface.co/harshdevjha/indicclaimver-labse-retriever) |
| mDeBERTa classifier | Classifies claim/evidence pairs as `SUPPORTS` or `REFUTES` | [harshdevjha/indicclaimver-mdeberta-classifier](https://huggingface.co/harshdevjha/indicclaimver-mdeberta-classifier) |

Reported performance on the development data:

| Metric | Off-the-shelf LaBSE | Fine-tuned LaBSE (this repo) |
|---|---|---|
| Success@3 | 0.664 | **0.793** |
| nDCG@3 | 0.464 | **0.502** |

| Classifier | Macro-F1 | SUPPORTS F1 | REFUTES F1 |
|---|---|---|---|
| Fine-tuned mDeBERTa | **0.89** | 0.92 | 0.85 |

These are model development-set metrics, not live per-claim confidence or
accuracy guarantees.


### Fetch and Use the Published Models

The project loads local model folders by default. To use the published models instead, set the model variables in PowerShell before running the verifier:

```powershell
$env:FACTCHECK_CLASSIFIER_MODEL = "harshdevjha/indicclaimver-mdeberta-classifier"
$env:FACTCHECK_RERANK_MODEL = "harshdevjha/indicclaimver-labse-retriever"

python -m factcheck `
  --claim "India won the 2024 T20 World Cup" `
  --language english
```

Transformers and Sentence Transformers fetch the repositories from Hugging Face on first use and cache them locally; subsequent runs load from that cache. The same repositories can be loaded directly from Python:

```python
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

retriever = SentenceTransformer(
    "harshdevjha/indicclaimver-labse-retriever"
)
classifier_id = "harshdevjha/indicclaimver-mdeberta-classifier"
tokenizer = AutoTokenizer.from_pretrained(classifier_id)
classifier = AutoModelForSequenceClassification.from_pretrained(classifier_id)
```

Both models are public, so a Hugging Face token is not needed unless Hub access requirements change. The classifier is for claim/evidence pairs; the retriever produces embeddings for passage ranking, not verdict labels.

## Python API

The same verifier can be called from a web server, browser extension, or UI:

```python
from factcheck import check_claim

result = check_claim(
    "India won the 2024 T20 World Cup",
    language="english",
)
print(result["verdict"])
```

## Retrieval Design

Search uses language-specific trusted-source allow-lists first, including
fact-check, official, news, and sports sources, then an
unrestricted Serper fallback for claims that are not covered by those sites.
Wikipedia is queried in the selected language. Pages are extracted when
possible, with search snippets as a fallback. Duplicate passages are removed
with embedding similarity and remaining passages are ranked against the claim.

Only two generated query variants are searched. Each query is capped at three
allow-list batches, page extraction runs concurrently, and embedding models
load lazily. These limits keep one live check from multiplying into dozens of
serial network and model operations.

## Project Layout

```text
factcheck/
  __main__.py       # python -m factcheck
  cli.py            # command-line interface
  verifier.py       # public true/false/needs_review API
  retrieval.py      # live search, page extraction, ranking
  summarize.py      # grounded Ollama calls
  classifier.py     # trained classifier adapter

models/
  retriever/        # trained passage-ranking model
  classifier/       # trained claim/evidence classifier
```

The project contains only the live verification runtime and the trained model
artifacts it needs. New application code should import `factcheck`.

## Limitations

This is evidence-assisted verification, not a guarantee of truth. Search
coverage, page availability, source quality, model calibration, and rapidly
changing events can all affect the result. Treat `needs_review` as a normal
and useful outcome for claims that require human judgment.

## 🏆 Hackathon Win
ProofLine won the **ElevenLabs Track Prize** at **Hacknex 2026**.

## Team
| Name | Role |
|------|------|
| [Amit Kumar Yadav](https://github.com/Amit-11-Yadav) | Backend development |
| [Dev](https://github.com/harshdevjha) | ML model |
| [Dheeraj](https://github.com/dheerajpatel003300-svg) | Project integration and coordination |