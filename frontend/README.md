# Live-Claim-Verifier

Fact checker

A responsive React interface for checking one claim against current web evidence. The UI does not produce verdicts itself; it sends a request to the fact-checking API and displays its result, confidence, evidence, and sources.

## Run locally

Install Node.js 20 or later, then from this directory run:

```powershell
npm ci
npm run dev
```

To build for production, run `npm run build`.

## Connect the verifier

By default, the UI sends requests to `/api/check-claim`, which matches the Python verifier API. During local development Vite proxies `/api` to `http://127.0.0.1:8000`; the localhost API does not require a custom `FACTCHECK_API_KEY`. Backend provider credentials are loaded from the root `.env` at API startup. Set `FACTCHECK_API_PROXY` to change the proxy target. In production Caddy supplies the required key server-side; do not place it in frontend code.

The endpoint should accept `POST` JSON in this shape:

```json
{
  "claim": "India won the 2024 T20 World Cup",
  "language": "english",
  "with_justification": false
}
```

The API returns JSON with `verdict` set to `true`, `false`, or `needs_review`. It also returns `confidence` as the absolute magnitude of `final_score` (not a probability), the signed `final_score`, combined `evidence`, local `sources` (`title` and `url`), `reason`, and optional `justification`.

## Voice input and output

The microphone control records a claim and sends it to the backend for ElevenLabs Scribe transcription. The `Read aloud` option automatically speaks completed results; the result panel also has a manual listen control. The browser will ask for microphone permission when recording starts.

Set `ELEVENLABS_API_KEY` in the repository-root `.env` file and restart the backend. The optional `ELEVENLABS_TTS_VOICE_ID` selects the voice; it defaults to the ElevenLabs George voice. Keep the API key on the backend and never add it to a `VITE_` variable or frontend source.

For production, the root Docker Compose stack builds this frontend and routes it through Caddy to FastAPI. See the root `DEPLOY_VULTR.md` for setup.
