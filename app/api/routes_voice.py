"""Voice message (STT + LangGraph + TTS) and Voice Call (Session + WebSocket) routes."""
from __future__ import annotations

import json
import logging

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)

from app.agent.prompts import build_intake_prompt
from app.api.auth import decode_token, get_current_user_id
from app.api.routes_chat import run_chat_turn
from app.config import settings
from app.domain.models import (
    AssistantRole,
    ChatRequest,
    VoiceCallSessionRequest,
    VoiceCallSessionResponse,
    VoiceChatResponse,
)
from app.services.lawyers import lawyers_repo
from app.services.voice import (
    create_realtime_call_session,
    encode_audio_base64,
    synthesize_speech,
    transcribe_audio,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/voice", tags=["voice"])


@router.post("/message", response_model=VoiceChatResponse)
async def voice_message(
    thread_id: str = Form(...),
    role: AssistantRole = Form(AssistantRole.LEGAL_INTAKE),
    return_audio: bool = Form(True),
    language: str = Form("auto"),
    audio: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
) -> VoiceChatResponse:
    """Process a voice message: Audio -> STT -> LangGraph -> (optional) TTS."""
    raw_bytes = await audio.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty audio file")

    transcript = await transcribe_audio(
        raw_bytes,
        filename=audio.filename or "voice.m4a",
        language=language,
    )
    if not transcript:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Could not transcribe audio")

    chat_res = await run_chat_turn(
        user_id,
        ChatRequest(thread_id=thread_id, message=transcript, role=role),
    )

    audio_b64: str | None = None
    if return_audio and chat_res.reply:
        try:
            tts_bytes = await synthesize_speech(chat_res.reply)
            audio_b64 = encode_audio_base64(tts_bytes)
        except Exception:
            logger.warning("TTS synthesis failed; client will use browser speech fallback", exc_info=True)

    return VoiceChatResponse(
        **chat_res.model_dump(),
        transcript=transcript,
        audio_base64=audio_b64,
    )


@router.post("/tts")
async def text_to_speech_endpoint(
    payload: dict = Body(...),
    user_id: str = Depends(get_current_user_id),
) -> dict:
    """On-demand TTS for any assistant message (ChatGPT-style 'Listen' button)."""
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Text is required")
    audio_bytes = await synthesize_speech(text)
    return {
        "audio_base64": encode_audio_base64(audio_bytes),
        "audio_mime_type": "audio/mpeg",
    }


@router.post("/call/session", response_model=VoiceCallSessionResponse)
async def start_voice_call_session(
    req: VoiceCallSessionRequest,
    user_id: str = Depends(get_current_user_id),
) -> VoiceCallSessionResponse:
    """Initialize a Voice Call session (OpenAI Realtime if available + WebSocket relay path)."""
    instructions = build_intake_prompt(lawyers_repo.practice_areas())
    realtime = await create_realtime_call_session(instructions=instructions, voice=req.voice)
    return VoiceCallSessionResponse(
        thread_id=req.thread_id,
        provider="openai_realtime" if realtime else "ws_relay",
        model=settings.voice_realtime_model,
        ws_path=f"/api/v1/voice/call/ws/{req.thread_id}",
        realtime_session=realtime,
    )


@router.websocket("/call/ws/{thread_id}")
async def voice_call_websocket(websocket: WebSocket, thread_id: str) -> None:
    """Full-duplex WebSocket for Voice Call turns (accepts binary audio or JSON text)."""
    token = websocket.query_params.get("token")
    debug_user = websocket.query_params.get("debug_user")
    if token:
        user_id = decode_token(token)
    elif settings.debug and debug_user:
        user_id = debug_user
    else:
        await websocket.close(code=1008)
        return

    await websocket.accept()
    try:
        while True:
            packet = await websocket.receive()
            try:
                if "bytes" in packet and packet["bytes"]:
                    transcript = await transcribe_audio(packet["bytes"], filename="call_chunk.webm", language="auto")
                elif "text" in packet and packet["text"]:
                    try:
                        data = json.loads(packet["text"])
                        transcript = str(data.get("text") or "").strip()
                    except json.JSONDecodeError:
                        transcript = packet["text"].strip()
                else:
                    continue

                if not transcript:
                    await websocket.send_json({"error": "لم أتمكن من سماع صوت واضح، حاول التحدث مرة أخرى."})
                    continue

                # Send transcript immediately so it appears in chat without waiting for LLM + TTS
                await websocket.send_json({"type": "transcript", "transcript": transcript})

                chat_res = await run_chat_turn(
                    user_id,
                    ChatRequest(thread_id=thread_id, message=transcript),
                )
                audio_b64: str | None = None
                if chat_res.reply:
                    try:
                        audio_b64 = encode_audio_base64(await synthesize_speech(chat_res.reply))
                    except Exception:
                        logger.warning("TTS failed on voice call turn", exc_info=True)

                await websocket.send_json({
                    "type": "reply",
                    "transcript": transcript,
                    "reply": chat_res.reply,
                    "directive": chat_res.directive.model_dump(mode="json"),
                    "case": chat_res.case if isinstance(chat_res.case, dict) else chat_res.case.model_dump(mode="json"),
                    "audio_base64": audio_b64,
                })
            except Exception as exc:
                logger.exception("Voice call turn failed")
                await websocket.send_json({"error": f"تعذر معالجة الدور الصوتي: {exc}"})
    except WebSocketDisconnect:
        logger.info("Voice call WebSocket disconnected for thread %s", thread_id)
