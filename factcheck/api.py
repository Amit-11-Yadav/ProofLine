"""HTTP API for the claim verification pipeline."""

import asyncio
import hmac
import os
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AliasChoices, BaseModel, Field
from starlette.concurrency import run_in_threadpool
from dotenv import load_dotenv
import requests
from urllib.parse import quote

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

from factcheck.verifier import check_claim


app = FastAPI(title="IndicClaimVer API", version="1.0.0")
allowed_origins = [
    origin.strip()
    for origin in os.environ.get("FACTCHECK_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

_verification_slots = asyncio.Semaphore(
    max(1, int(os.environ.get("FACTCHECK_MAX_CONCURRENT", "1")))
)


def _public_search_error(message: str) -> str:
    lowered = message.lower()
    key_name = "SERPER_API_KEY"
    if key_name.lower() in lowered and (
        "not set" in lowered
        or "not configured" in lowered
        or f"set {key_name.lower()}" in lowered
    ):
        return f"Search is not configured. Set {key_name} in the backend environment and restart it."
    if "401" in lowered:
        return "Search authentication failed. Check that the Serper API key is valid and active."
    if "402" in lowered:
        return "Search provider rejected the request for insufficient credits or a spending limit."
    if "403" in lowered:
        return "Search provider denied the request. Check key permissions, quota, and account status."
    if "429" in lowered or "rate limit" in lowered:
        return "Search provider rate limit reached. Wait and retry."
    return "Search request failed. Check backend logs for details."


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=1, max_length=5000)
    language: Literal["english", "hindi", "bengali", "codemix"] = "english"
    max_passages: int = Field(default=3, ge=1, le=10)
    include_justification: bool = Field(
        default=False,
        validation_alias=AliasChoices("include_justification", "with_justification"),
    )


class TextToSpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


def _elevenlabs_api_key() -> str:
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Speech features are not configured. Set ELEVENLABS_API_KEY in the backend environment.",
        )
    return api_key


def _raise_elevenlabs_error(response: requests.Response, action: str) -> None:
    try:
        provider_detail = response.json().get("detail", {})
    except ValueError:
        provider_detail = {}
    if not isinstance(provider_detail, dict):
        provider_detail = {}

    if provider_detail.get("status") == "api_key_id_used_as_api_key":
        detail = (
            "ELEVENLABS_API_KEY is an API key ID, not the secret API key. "
            "Create or rotate an ElevenLabs API key, put the full key (starts with sk_) "
            "in the root .env, and restart the backend."
        )
    elif provider_detail.get("status") == "detected_unusual_activity":
        detail = (
            "ElevenLabs has disabled Free Tier access for unusual activity on this account. "
            "Upgrade the account or contact ElevenLabs support to restore access."
        )
    elif provider_detail.get("status") == "invalid_api_key":
        detail = "ElevenLabs rejected the secret API key. Check that it is active and has speech permissions."
    elif response.status_code in (401, 403):
        detail = "ElevenLabs rejected the API key. Check its validity and permissions."
    elif response.status_code == 429:
        detail = "ElevenLabs rate limit or quota reached. Check the account usage and retry."
    else:
        detail = f"ElevenLabs {action} failed (HTTP {response.status_code})."
    raise HTTPException(status_code=502, detail=detail)


async def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("FACTCHECK_API_KEY")
    if not expected:
        if os.environ.get("FACTCHECK_REQUIRE_API_KEY", "false").lower() != "true":
            return
        raise HTTPException(status_code=503, detail="Verification API key is not configured")
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.post("/api/verify", dependencies=[Depends(require_api_key)])
@app.post("/api/check-claim", dependencies=[Depends(require_api_key)])
async def verify(request: VerifyRequest):
    async with _verification_slots:
        result = await run_in_threadpool(
            check_claim,
            request.claim,
            language=request.language,
            max_passages=request.max_passages,
            include_justification=request.include_justification,
        )
    if result.get("reason") == "search_provider_error" and result.get("error"):
        result["error"] = _public_search_error(str(result["error"]))
    score = float(result.get("final_score") or 0.0)
    final_verdict = str(
        result.get("final_verdict", result.get("verdict", "NEEDS_REVIEW"))
    ).lower()
    if final_verdict not in {"true", "false", "needs_review"}:
        final_verdict = "needs_review"
    result["verdict"] = final_verdict
    classifier_ran = result.get("classifier_confidence") is not None
    result["confidence"] = (
        min(max(float(result["classifier_confidence"]), 0.0), 1.0)
        if classifier_ran
        else None
    )
    result["confidence_kind"] = (
        "local_classifier_confidence" if classifier_ran else "not_evaluated"
    )
    result["evidence"] = result.get("evidence", "")
    result["justification"] = result.get("justification")
    return result


@app.post("/api/speech-to-text", dependencies=[Depends(require_api_key)])
async def speech_to_text(
    request: Request,
    language: Literal["english", "hindi", "bengali", "codemix"] = "english",
):
    audio = await request.body()
    if not audio:
        raise HTTPException(status_code=400, detail="No audio was received.")
    if len(audio) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio must be smaller than 25 MB.")

    content_type = request.headers.get("content-type", "application/octet-stream")
    media_type = content_type.split(";", 1)[0].strip().lower()
    extension = {
        "audio/webm": ".webm",
        "audio/mp4": ".mp4",
        "audio/ogg": ".ogg",
        "audio/wav": ".wav",
        "audio/mpeg": ".mp3",
    }.get(media_type, ".audio")
    form_data = {
        "model_id": "scribe_v2",
        "tag_audio_events": "false",
    }
    language_codes = {"english": "en", "hindi": "hi", "bengali": "bn"}
    if language != "codemix":
        form_data["language_code"] = language_codes[language]

    try:
        response = await run_in_threadpool(
            requests.post,
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": _elevenlabs_api_key()},
            data=form_data,
            files={"file": (f"claim{extension}", audio, media_type)},
            timeout=(10, 90),
        )
    except requests.Timeout as exc:
        raise HTTPException(status_code=504, detail="ElevenLabs transcription timed out.") from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Could not connect to ElevenLabs transcription.") from exc

    if not response.ok:
        _raise_elevenlabs_error(response, "transcription")
    try:
        transcription = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="ElevenLabs returned an invalid transcription response.") from exc
    text = transcription.get("text")
    if not isinstance(text, str):
        raise HTTPException(status_code=502, detail="ElevenLabs returned no transcript text.")
    return {
        "text": text,
        "language_code": transcription.get("language_code"),
    }


@app.post("/api/text-to-speech", dependencies=[Depends(require_api_key)])
async def text_to_speech(request: TextToSpeechRequest):
    voice_id = os.environ.get("ELEVENLABS_TTS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb").strip()
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{quote(voice_id, safe='')}"
    try:
        response = await run_in_threadpool(
            requests.post,
            url,
            params={"output_format": "mp3_44100_128"},
            headers={"xi-api-key": _elevenlabs_api_key()},
            json={"text": request.text, "model_id": "eleven_multilingual_v2"},
            timeout=(10, 90),
        )
    except requests.Timeout as exc:
        raise HTTPException(status_code=504, detail="ElevenLabs speech generation timed out.") from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Could not connect to ElevenLabs text-to-speech.") from exc

    if not response.ok:
        _raise_elevenlabs_error(response, "speech generation")
    return Response(
        content=response.content,
        media_type=response.headers.get("content-type", "audio/mpeg"),
    )