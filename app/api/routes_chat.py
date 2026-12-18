"""Chat, streaming SSE, document upload, orders, and history REST endpoints."""
from __future__ import annotations

import asyncio
import base64
import json
import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage

from app.agent.graph import get_async_graph
from app.api.auth import get_current_user_id
from app.config import settings
from app.domain.models import AssistantRole, ChatRequest, ChatResponse, UIAction, UIDirective
from app.rag.arabic_text import fix_arabic_pdf_text
from app.services.backend_client import backend_client
from app.services.conversation_log import delete_thread, get_thread_history, list_threads, log_turn
from app.services.lawyers import lawyers_repo
from app.services.orders import orders_repo

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["assistant"])


def _graceful_error_response(req: ChatRequest, message: str) -> ChatResponse:
    directive = UIDirective(
        action=UIAction.SHOW_ERROR,
        payload={"message": message, "retry_message": req.message},
        suggested_replies=["إعادة المحاولة"],
        input_enabled=True,
    )
    return ChatResponse(
        thread_id=req.thread_id,
        role=req.role,
        reply=message,
        case={},
        directive=directive,
    )


async def run_chat_turn(user_id: str, req: ChatRequest) -> ChatResponse:
    """Execute one LangGraph conversation turn with persistent checkpointing & graceful error recovery."""
    graph = await get_async_graph()
    config = {"configurable": {"thread_id": f"{user_id}:{req.thread_id}"}}
    initial_input = {
        "messages": [HumanMessage(content=req.message)],
        "user_id": user_id,
        "thread_id": req.thread_id,
        "role": req.role.value,
    }

    try:
        result = await asyncio.wait_for(
            graph.ainvoke(initial_input, config=config),
            timeout=settings.turn_timeout_seconds,
        )
    except TimeoutError:
        logger.warning("Chat turn timed out for thread %s", req.thread_id)
        return _graceful_error_response(
            req,
            "استغرق الرد وقتاً أطول من المعتاد. يمكنك الضغط على «إعادة المحاولة» أو إعادة إرسال رسالتك.",
        )
    except Exception:
        logger.exception("Chat turn failed for thread %s", req.thread_id)
        return _graceful_error_response(
            req,
            "حدث خلل مؤقت أثناء معالجة رسالتك. لم نفقد أي بيانات من محادثتك — حاول مرة أخرى الآن.",
        )

    directive_raw = result.get("directive") or UIDirective(
        action=UIAction.SHOW_CHAT,
        payload={"message": "حدث خطأ غير متوقع، حاول مرة أخرى."},
    ).model_dump(mode="json")
    directive = UIDirective(**directive_raw)

    messages = result.get("messages") or []
    reply = str(messages[-1].content) if messages else ""
    case_data = result.get("case") or {}

    log_turn(req.thread_id, {
        "user_id": user_id,
        "role": req.role.value,
        "input": req.message,
        "reply": reply,
        "action": directive.action.value,
        "directive": directive.model_dump(mode="json"),
        "case": case_data,
    })

    return ChatResponse(
        thread_id=req.thread_id,
        role=req.role,
        reply=reply,
        case=case_data,
        directive=directive,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    req: ChatRequest,
    user_id: str = Depends(get_current_user_id),
) -> ChatResponse:
    return await run_chat_turn(user_id, req)


@router.post("/chat/stream")
async def chat_stream_endpoint(
    req: ChatRequest,
    user_id: str = Depends(get_current_user_id),
) -> StreamingResponse:
    """Server-Sent Events (SSE) endpoint for smooth ChatGPT-style streaming replies."""
    async def event_stream():
        yield f"data: {json.dumps({'type': 'status', 'text': 'جاري تحليل رسالتك...'}, ensure_ascii=False)}\n\n"
        res = await run_chat_turn(user_id, req)

        words = (res.reply or "").split(" ")
        for i in range(0, len(words), 3):
            chunk = (" " if i > 0 else "") + " ".join(words[i : i + 3])
            yield f"data: {json.dumps({'type': 'delta', 'text': chunk}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.02)

        payload = res.model_dump(mode="json")
        yield f"data: {json.dumps({'type': 'done', 'data': payload}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


async def _extract_uploaded_summary(filename: str, content_type: str, raw: bytes) -> str:
    lower = (filename or "").lower()
    if lower.endswith(".txt") or lower.endswith(".md"):
        return raw.decode("utf-8", errors="ignore")[:2500]
    if lower.endswith(".pdf"):
        import pymupdf

        doc = pymupdf.open(stream=raw, filetype="pdf")
        pages = [fix_arabic_pdf_text(p.get_text("text") or "") for p in doc[:5]]
        return "\n".join(p for p in pages if p.strip())[:2500]
    if (content_type or "").startswith("image/") or lower.endswith((".png", ".jpg", ".jpeg", ".webp")):
        if settings.openai_api_key:
            from openai import AsyncOpenAI

            b64 = base64.b64encode(raw).decode("ascii")
            mime = content_type or "image/jpeg"
            resp = await AsyncOpenAI(api_key=settings.openai_api_key).chat.completions.create(
                model="gpt-4o-mini",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "لخّص محتوى هذه الوثيقة أو الصورة القانونية باختصار شديد باللغة العربية (بدون تقديم استشارة قانونية)."},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }],
                max_tokens=350,
            )
            return (resp.choices[0].message.content or "").strip()
    return ""


@router.post("/chat/upload", response_model=ChatResponse)
async def upload_document_chat(
    thread_id: str = Form(...),
    note: str = Form(""),
    role: AssistantRole = Form(AssistantRole.LEGAL_INTAKE),
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
) -> ChatResponse:
    """Upload a PDF, text file, or image (e.g., contract photo) and route it to the assistant."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")
    extracted = await _extract_uploaded_summary(file.filename or "", file.content_type or "", raw)
    if not extracted:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="تعذر قراءة محتوى الملف. الصيغ المدعومة: PDF، TXT، والصور.",
        )
    combined = f"{note.strip()}\n[محتوى المستند المرفق ({file.filename})]:\n{extracted}".strip()
    return await run_chat_turn(
        user_id,
        ChatRequest(thread_id=thread_id, message=combined, role=role),
    )


@router.post("/orders/{order_id}/confirm")
async def confirm_order(
    order_id: str,
    user_id: str = Depends(get_current_user_id),
) -> dict:
    order = orders_repo.get(order_id)
    if not order or order["user_id"] != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found")
    updated = orders_repo.mark_paid(order_id)
    lawyer_id = (updated.get("lawyer") or {}).get("lawyer_id")
    return {
        "order": updated,
        "directive": UIDirective(
            action=UIAction.SHOW_CONFIRMATION,
            payload={
                "order": updated,
                "message": "تم تأكيد الدفع وحجز المحامي بنجاح.",
                "lawyer_id": lawyer_id,
                "lawyer_profile_url": f"/api/v1/lawyers/{lawyer_id}" if lawyer_id else None,
                "contact_enabled": True,
            },
            suggested_replies=["لدي قضية أخرى", "متابعة حالة الطلب"],
            input_enabled=True,
        ).model_dump(mode="json"),
    }


@router.post("/orders/{order_id}/cancel")
async def cancel_order(
    order_id: str,
    user_id: str = Depends(get_current_user_id),
) -> dict:
    order = orders_repo.get(order_id)
    if not order or order["user_id"] != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found")
    updated = orders_repo.cancel(order_id)
    return {"order": updated}


@router.get("/lawyers/practice-areas")
async def list_practice_areas() -> dict:
    return {"practice_areas": lawyers_repo.practice_areas()}


@router.get("/lawyers/{lawyer_id}")
async def get_lawyer_profile(lawyer_id: str) -> dict:
    """Return full public profile of a lawyer for the client app's profile page."""
    lawyer = lawyers_repo.get(lawyer_id)
    if not lawyer:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Lawyer not found")
    return {"lawyer": lawyer.model_dump(mode="json")}


@router.post("/backend/sync-lawyers")
async def sync_lawyers_from_backend(
    user_id: str = Depends(get_current_user_id),
) -> dict:
    count = await backend_client.sync_lawyers()
    return {"synced_count": count, "backend_enabled": backend_client.enabled}


@router.get("/threads")
async def list_user_threads(
    user_id: str = Depends(get_current_user_id),
) -> dict:
    return {"threads": list_threads(user_id)}


@router.get("/threads/{thread_id}")
async def get_user_thread_history(
    thread_id: str,
    user_id: str = Depends(get_current_user_id),
) -> dict:
    return {"thread_id": thread_id, "turns": get_thread_history(user_id, thread_id)}


@router.delete("/threads/{thread_id}")
async def delete_user_thread(
    thread_id: str,
    user_id: str = Depends(get_current_user_id),
) -> dict:
    deleted = delete_thread(user_id, thread_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found")
    return {"deleted": True, "thread_id": thread_id}
