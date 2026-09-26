# Vultr Deployment

The Compose stack deploys the React frontend, FastAPI verifier, private Ollama
service, and Caddy HTTPS reverse proxy. The backend image starts
`backend.main:app`, which exposes the verifier implemented in `factcheck/`.
The browser calls same-origin `/api/check-claim`. Caddy attaches the
server-only `FACTCHECK_API_KEY` before forwarding to FastAPI, so the API secret
is never sent to the browser. Production requires this key; localhost does not.

## Instance Requirements

- Normal verification does not require Ollama. A Vultr GPU is recommended to
  accelerate the retriever/classifier; CPU deployments work but will be slower.
- Ollama is optional and only needed for CLI-generated justifications.
- Install a supported NVIDIA driver, Docker Engine, Docker Compose v2, and the
  NVIDIA Container Toolkit on the instance.
- Allow inbound TCP 22, 80, and 443 in the Vultr firewall. Do not expose Ollama
  port 11434 publicly.
- Point a DNS A record for the chosen domain at the instance before enabling
  Caddy/TLS.

## Deploy

Clone the merged repository on the Vultr instance, then create the single
server-side config file:

```bash
cp .env.example .env
```

Edit `.env` on the server. Set a long random `FACTCHECK_API_KEY`, the Serper
key, and the real domain. All backend settings live in this one file. Keep
`.env` private and out of Git. Predictions use the local retriever, Ollama
summarizer, and trained classifier.

Validate the deployment configuration, build and start the frontend, API,
Ollama service, and HTTPS proxy:

```bash
docker compose config
docker compose --profile public up -d --build
```

Only pull `llama3.1:8b` with `docker compose exec ollama ollama pull llama3.1:8b`
if you plan to use optional CLI justifications.

The two fine-tuned Hugging Face models are downloaded into a persistent Docker
cache on first use. They are not copied into the image. The local copies in
`models/` total roughly 2.9 GB and are excluded from Git and the Docker build.

Caddy obtains and renews the TLS certificate. It serves the frontend at `/`,
proxies `/api/*` to FastAPI with the API key injected server-side, and forwards
`/healthz` to the API.

## Verify

On the server, check health:

```bash
curl http://127.0.0.1:8000/healthz
```

The frontend is available at `https://verify.example.com`. Caddy serves it
and forwards the same-origin UI request through to the protected FastAPI
backend, adding `X-API-Key` from the server environment. For direct API
diagnostics from a trusted machine (do not put the key in browser code):

```bash
curl https://verify.example.com/api/verify \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $FACTCHECK_API_KEY" \
  -d '{"claim":"India won the 2024 T20 World Cup","language":"english"}'
```

Expected request fields are `claim`, `language`, `max_passages`, and
`include_justification`. The response contains the local verdict, confidence,
evidence, and sources. Verification can take tens of seconds while network
retrieval and local inference run; client/proxy timeouts must allow for that.

## Request Contract

The frontend posts `claim`, `language`, and `with_justification` to
`/api/check-claim`. The API also exposes `/api/verify` and accepts
`include_justification` for direct clients. `verdict` is the local model's
`true`/`false`/`needs_review` decision. `confidence` is a model score, not a
calibrated probability.

If the frontend is hosted separately, set `FACTCHECK_CORS_ORIGINS` to its exact
origin and have a trusted backend add `X-API-Key`. Never put
`FACTCHECK_API_KEY` in a `VITE_*` variable or browser bundle.