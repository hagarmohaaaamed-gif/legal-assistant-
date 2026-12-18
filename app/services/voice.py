"""Voice services: Speech-to-Text (OpenAI Whisper or free Gemini Multimodal), TTS, and Voice Call."""
from __future__ import annotations

import base64
import io
import logging
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


def _openai_client():
    from openai import AsyncOpenAI

    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    return AsyncOpenAI(api_key=settings.openai_api_key)


def _guess_mime(filename: str) -> str:
    ext = (filename or "").lower().rsplit(".", 1)[-1]
    return {
        "webm": "audio/webm",
        "m4a": "audio/mp4",
        "mp4": "audio/mp4",
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "ogg": "audio/ogg",
    }.get(ext, "audio/webm")


async def _transcribe_with_gemini(audio_bytes: bytes, filename: str, language: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.google_api_key)
    mime = _guess_mime(filename)
    prompt = (
        "استمع للملف الصوتي واكتب النص المنطوق فقط كما هو بدون أي مقدمات أو شرح. "
        f"اللغة المتوقعة: {language}."
    )
    resp = await client.aio.models.generate_content(
        model=settings.llm_model or "gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime),
            prompt,
        ],
    )
    return (resp.text or "").strip()


async def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "voice.webm",
    language: str | None = "auto",
) -> str:
    """Convert a client voice message into text (auto-detects Arabic, English, French, etc.)."""
    lang_param = None if (not language or language.lower() == "auto") else language
    if settings.openai_api_key:
        buf = io.BytesIO(audio_bytes)
        buf.name = filename or "voice.webm"
        kwargs: dict[str, Any] = {
            "model": settings.voice_stt_model,
            "file": buf,
            "prompt": "Legal consultation conversation in Arabic, English, French, Spanish, German, Turkish, or other languages.",
        }
        if lang_param:
            kwargs["language"] = lang_param
        resp = await _openai_client().audio.transcriptions.create(**kwargs)
        return (resp.text or "").strip()

    if settings.google_api_key:
        return await _transcribe_with_gemini(audio_bytes, filename, lang_param or "auto")

    raise RuntimeError("No STT provider configured (need OPENAI_API_KEY or GOOGLE_API_KEY).")


def _pick_edge_voice(text: str) -> str:
    sample = text or ""
    if any("\u0600" <= ch <= "\u06ff" for ch in sample):
        return "ar-SA-ZariyahNeural"
    if any("\u0400" <= ch <= "\u04ff" for ch in sample):
        return "ru-RU-SvetlanaNeural"
    if any("\u4e00" <= ch <= "\u9fff" for ch in sample):
        return "zh-CN-XiaoxiaoNeural"
    if any("\u0900" <= ch <= "\u097f" for ch in sample):
        return "hi-IN-SwaraNeural"
    low = sample.lower()
    if any(w in low for w in ("bonjour", "merci", "avocat", "contrat", "tribunal")):
        return "fr-FR-DeniseNeural"
    if any(w in low for w in ("hola", "abogado", "contrato", "gracias")):
        return "es-ES-ElviraNeural"
    if any(w in low for w in ("hallo", "anwalt", "vertrag", "danke")):
        return "de-DE-KatjaNeural"
    if any(w in low for w in ("merhaba", "avukat", "sözleşme", "teşekkür")):
        return "tr-TR-EmelNeural"
    return "en-US-JennyNeural"


_TTS_CACHE: dict[tuple[str, str], bytes] = {}


async def synthesize_speech(
    text: str,
    voice: str | None = None,
) -> bytes:
    """Convert assistant reply text into MP3 audio bytes with in-memory cache for fast greetings."""
    chosen_voice = voice or settings.voice_tts_voice
    cache_key = (chosen_voice, text.strip())
    if cache_key in _TTS_CACHE:
        return _TTS_CACHE[cache_key]

    if settings.openai_api_key:
        resp = await _openai_client().audio.speech.create(
            model=settings.voice_tts_model,
            voice=chosen_voice,
            input=text,
            response_format="mp3",
            speed=1.08,
        )
        audio = resp.read()
        if len(text) <= 220 and len(_TTS_CACHE) < 64:
            _TTS_CACHE[cache_key] = audio
        return audio

    import edge_tts

    tts_voice = _pick_edge_voice(text)
    communicate = edge_tts.Communicate(text, tts_voice)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            chunks.append(chunk["data"])
    return b"".join(chunks)


def encode_audio_base64(audio_bytes: bytes) -> str:
    return base64.b64encode(audio_bytes).decode("ascii")


async def create_realtime_call_session(
    *,
    instructions: str,
    voice: str | None = None,
) -> dict[str, Any] | None:
    """Request an ephemeral OpenAI Realtime session for low-latency WebRTC/WS voice calls."""
    if not settings.openai_api_key:
        return None
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/realtime/sessions",
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.voice_realtime_model,
                    "voice": voice or settings.voice_tts_voice,
                    "instructions": instructions,
                },
            )
            if resp.is_success:
                return resp.json()
            logger.warning("Realtime session creation returned %s: %s", resp.status_code, resp.text)
    except Exception:
        logger.warning("Failed to create OpenAI Realtime session; falling back to WS relay", exc_info=True)
    return None
