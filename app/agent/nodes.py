"""LangGraph nodes: intake, scope/advice guardrails, service classification, recommendation, and selection."""
from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.agent.grounding import (
    WIDEN_BUDGET,
    WIDEN_JURISDICTION,
    case_ready_for_match,
    enforce_intake_scope,
    is_greeting,
    recommendation_prefix,
)
from app.agent.llm import invoke_structured, invoke_text
from app.agent.prompts import (
    RECOMMEND_SYSTEM_PROMPT,
    SELECTION_SYSTEM_PROMPT,
    build_intake_prompt,
)
from app.agent.state import AgentState
from app.config import settings
from app.domain.models import (
    SERVICE_TYPE_LABELS_AR,
    CaseFile,
    IntakeAnalysis,
    Recommendation,
    SelectionIntent,
    ServiceType,
    UIAction,
    UIDirective,
)
from app.rag.search import lawyer_details_impl, search_lawyers_impl
from app.services import fees, payments
from app.services.lawyers import lawyers_repo
from app.services.orders import orders_repo

logger = logging.getLogger(__name__)


def _last_user_text(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content or "").strip()
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("content") or "").strip()
    return ""


def _is_english_text(text: str) -> bool:
    latin = sum(1 for ch in (text or "") if "a" <= ch.lower() <= "z")
    arabic = sum(1 for ch in (text or "") if "\u0600" <= ch <= "\u06ff")
    return latin > arabic


def _greeting_reply(*, preserve_case: bool, user_text: str = "") -> dict[str, Any]:
    """Deterministic greeting response that matches the client's language."""
    if _is_english_text(user_text):
        reply = (
            "Hello! I am your legal assistant. "
            "Briefly describe your legal issue and I will recommend the best 3 lawyers for you."
        )
        suggestions = [
            "Labor / employment issue",
            "Contract review",
            "Commercial dispute",
            "Family law matter",
        ]
    else:
        prefix = "وعليكم السلام ورحمة الله وبركاته. " if "سلام" in (user_text or "") else ""
        reply = (
            f"{prefix}أهلاً بك — أنا مساعدك القانوني. "
            "صف لي مشكلتك باختصار لأرشّح لك أنسب 3 محامين."
        )
        suggestions = [
            "لدي مشكلة عمالية",
            "أحتاج مراجعة عقد",
            "نزاع تجاري أو مالي",
            "قضية أحوال شخصية",
        ]

    directive = UIDirective(
        action=UIAction.SHOW_CHAT,
        payload={"message": reply},
        suggested_replies=suggestions,
    ).model_dump(mode="json")

    out: dict[str, Any] = {
        "messages": [AIMessage(content=reply)],
        "directive": directive,
        "stage": "intake",
    }
    if not preserve_case:
        out["case"] = {}
    return out


def _merge_case(existing: dict, incoming: CaseFile) -> dict:
    """Merge newly extracted fields into existing CaseFile without losing prior facts."""
    merged = dict(existing or {})
    inc = incoming.model_dump(mode="json")
    for k, v in inc.items():
        if v is None or v == "" or v == []:
            continue
        if k in ("parties", "key_facts"):
            prev = list(merged.get(k) or [])
            for item in v:
                if item not in prev:
                    prev.append(item)
            merged[k] = prev
        else:
            merged[k] = v
    return merged


async def intake_node(state: AgentState) -> dict[str, Any]:
    """Extract CaseFile + ServiceType, enforce scope/no-advice guardrails, and ask 1 clarifying question."""
    user_text = _last_user_text(state.get("messages") or [])
    existing_case = dict(state.get("case") or {})
    widen_j = bool(state.get("widen_jurisdiction"))
    widen_b = bool(state.get("widen_budget"))

    if is_greeting(user_text):
        has_open_case = bool(existing_case.get("summary") or existing_case.get("key_facts"))
        try:
            ai_greet = await invoke_text(
                [
                    SystemMessage(
                        content=(
                            "أنت مساعد قانوني ذكي ومهذب لمنصة المحامين. "
                            "ردّ على تحية العميل بأسلوب طبيعي ودافئ وغير مكرر وبنفس لغته (إذا سلّم بالسلام فردّ السلام كاملاً)، "
                            "وادعُه باختصار لوصف مشكلته القانونية لتوصيله بالمحامي المناسب. جملتان فقط بدون أي استشارة قانونية."
                        )
                    ),
                    HumanMessage(content=user_text),
                ],
                temperature=0.7,
            )
            reply_text = str(ai_greet.content or "").strip()
            if reply_text:
                suggestions = (
                    ["Labor / employment issue", "Contract review", "Commercial dispute", "Family law matter"]
                    if _is_english_text(user_text)
                    else ["لدي مشكلة عمالية", "أحتاج مراجعة عقد", "نزاع تجاري أو مالي", "قضية أحوال شخصية"]
                )
                out: dict[str, Any] = {
                    "messages": [AIMessage(content=reply_text)],
                    "directive": UIDirective(
                        action=UIAction.SHOW_CHAT,
                        payload={"message": reply_text},
                        suggested_replies=suggestions,
                    ).model_dump(mode="json"),
                    "stage": "intake",
                }
                if not has_open_case:
                    out["case"] = {}
                return out
        except Exception:
            logger.debug("LLM greeting fallback to deterministic reply")
        return _greeting_reply(preserve_case=has_open_case, user_text=user_text)

    if state.get("stage") == "checkout" and state.get("order") and any(
        kw in user_text for kw in ("متابعة حالة الطلب", "حالة الطلب", "طلبي", "الحجز")
    ):
        order_id = state["order"].get("order_id")
        latest = (orders_repo.get(order_id) if order_id else None) or state["order"]
        status_ar = {
            "pending": "قيد الانتظار (بانتظار الدفع)",
            "paid": "مدفوع ومؤكد — سيتواصل معك المحامي قريباً",
            "cancelled": "ملغي",
            "failed": "فشل الدفع",
        }.get(latest.get("status"), str(latest.get("status")))
        lawyer_name = (latest.get("lawyer") or {}).get("name", "")
        fee_obj = latest.get("fee") or {}
        total_val = fee_obj.get("total_minor", 0) / 100
        curr_code = str(fee_obj.get("currency") or settings.currency).upper()
        reply = (
            f"تفاصيل طلبك ({latest.get('order_id')}):\n"
            f"• الحالة: {status_ar}\n"
            f"• المحامي: {lawyer_name}\n"
            f"• الإجمالي: {total_val:.2f} {curr_code}"
        )
        directive = UIDirective(
            action=UIAction.SHOW_CHAT,
            payload={"message": reply, "order": latest},
            suggested_replies=["لدي قضية أخرى"],
        ).model_dump(mode="json")
        return {
            "messages": [AIMessage(content=reply)],
            "order": latest,
            "directive": directive,
            "stage": "checkout",
        }

    if state.get("stage") == "checkout" and any(
        kw in user_text for kw in ("قضية أخرى", "مشكلة أخرى", "محادثة جديدة", "حجز جديد")
    ):
        existing_case = {}
        widen_j = False
        widen_b = False
        reply = "بالتأكيد! صف لي مشكلتك القانونية الجديدة بإيجاز لأرشح لك أنسب 3 محامين."
        directive = UIDirective(
            action=UIAction.SHOW_CHAT,
            payload={"message": reply},
            suggested_replies=["مشكلة عمالية", "نزاع تجاري", "مراجعة عقد", "أحوال شخصية"],
        ).model_dump(mode="json")
        return {
            "messages": [AIMessage(content=reply)],
            "case": {},
            "candidates": [],
            "selected_lawyer_id": None,
            "order": None,
            "clarify_turns": 0,
            "widen_jurisdiction": False,
            "widen_budget": False,
            "directive": directive,
            "stage": "intake",
        }

    if WIDEN_JURISDICTION in user_text:
        widen_j = True
        if case_ready_for_match(existing_case, widen_jurisdiction=True):
            return {
                "case": existing_case,
                "widen_jurisdiction": True,
                "widen_budget": widen_b,
                "stage": "recommending",
            }
    if WIDEN_BUDGET in user_text:
        widen_b = True
        existing_case.pop("budget_max_hourly", None)
        if case_ready_for_match(existing_case, widen_jurisdiction=widen_j):
            return {
                "case": existing_case,
                "widen_jurisdiction": widen_j,
                "widen_budget": True,
                "stage": "recommending",
            }

    practice_areas = lawyers_repo.practice_areas()
    sys_prompt = build_intake_prompt(practice_areas)
    context_msg = (
        f"بيانات القضية الحالية:\n{json.dumps(existing_case, ensure_ascii=False)}\n"
        f"رسالة العميل الجديدة:\n{user_text}"
    )

    analysis = await invoke_structured(
        [SystemMessage(content=sys_prompt), HumanMessage(content=context_msg)],
        IntakeAnalysis,
        temperature=0.1,
    )

    merged_case = _merge_case(existing_case, analysis.case)
    clarify_turns = int(state.get("clarify_turns") or 0) + 1

    ready = (
        analysis.is_complete and case_ready_for_match(merged_case, widen_jurisdiction=widen_j)
    ) or (clarify_turns >= settings.max_clarify_turns and bool(merged_case.get("practice_area")))

    if ready:
        return {
            "case": merged_case,
            "clarify_turns": clarify_turns,
            "widen_jurisdiction": widen_j,
            "widen_budget": widen_b,
            "stage": "recommending",
        }

    reply = enforce_intake_scope(
        analysis.next_question or "هل يمكنك توضيح مشكلتك القانونية والمدينة المطلوبة؟",
        analysis.reply_mode,
    )
    directive = UIDirective(
        action=UIAction.SHOW_CHAT,
        payload={"message": reply, "case": merged_case},
        suggested_replies=analysis.quick_replies[:4],
    ).model_dump(mode="json")

    return {
        "messages": [AIMessage(content=reply)],
        "case": merged_case,
        "clarify_turns": clarify_turns,
        "widen_jurisdiction": widen_j,
        "widen_budget": widen_b,
        "directive": directive,
        "stage": "intake",
    }


async def recommend_node(state: AgentState) -> dict[str, Any]:
    """Run hybrid RAG search with hard filters and return top 3 grounded lawyer cards."""
    case = dict(state.get("case") or {})
    widen_j = bool(state.get("widen_jurisdiction"))
    widen_b = bool(state.get("widen_budget"))

    query_parts = [
        case.get("summary") or "",
        case.get("practice_area") or "",
        case.get("desired_outcome") or "",
        " ".join(case.get("key_facts") or []),
    ]
    query = " ".join(p for p in query_parts if p).strip() or "استشارة قانونية"

    jurisdiction = None if widen_j or case.get("urgency") == "emergency" else case.get("jurisdiction")
    raw_budget = case.get("budget_max_hourly")
    max_rate = None if (widen_b or raw_budget is None) else fees.to_sar(float(raw_budget), case.get("currency"))

    candidates = await search_lawyers_impl(
        query=query,
        practice_area=case.get("practice_area"),
        jurisdiction=jurisdiction,
        max_hourly_rate=max_rate,
        language=case.get("preferred_language"),
        top_k=settings.max_candidates,
    )

    if not candidates:
        suggestions = []
        reasons = []
        if not widen_j and jurisdiction:
            suggestions.append(WIDEN_JURISDICTION)
            reasons.append(f"مدينة ({jurisdiction})")
        if not widen_b and max_rate:
            suggestions.append(WIDEN_BUDGET)
            reasons.append(f"الميزانية ({max_rate})")
        if suggestions:
            reason_text = " أو ".join(reasons)
            reply = (
                f"لم أجد محامين متاحين حالياً في تخصص ({case.get('practice_area')}) ضمن {reason_text}. "
                "هل تود توسيع نطاق البحث؟"
            )
        else:
            reply = (
                "عذراً، لا يوجد محامون متاحون حالياً في هذا التخصص. "
                "يمكنك إعادة صياغة المشكلة أو اختيار تخصص آخر."
            )
        directive = UIDirective(
            action=UIAction.SHOW_CHAT,
            payload={"message": reply, "case": case},
            suggested_replies=suggestions,
        ).model_dump(mode="json")
        return {
            "messages": [AIMessage(content=reply)],
            "candidates": [],
            "directive": directive,
            "stage": "intake",
        }

    top_pool = candidates[: settings.max_candidates]
    valid_ids = {c["lawyer_id"] for c in top_pool}
    by_id = {c["lawyer_id"]: c for c in top_pool}

    service_enum = case.get("service_type")
    service_label = (
        SERVICE_TYPE_LABELS_AR.get(ServiceType(service_enum), "استشارة قانونية")
        if service_enum
        else "استشارة قانونية"
    )

    compact_pool = [
        {
            "lawyer_id": c["lawyer_id"],
            "name": c["name"],
            "practice_areas": c["practice_areas"],
            "rating": c["rating"],
        }
        for c in top_pool
    ]

    try:
        rec = await invoke_structured(
            [
                SystemMessage(content=RECOMMEND_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"القضية: {case.get('summary') or ''} | التخصص: {case.get('practice_area') or ''}\n"
                        f"نوع الخدمة: {service_label}\n"
                        f"المرشحون: {json.dumps(compact_pool, ensure_ascii=False)}"
                    )
                ),
            ],
            Recommendation,
            temperature=0.4,
        )
        ranked_cards = []
        seen_ids: set[str] = set()
        for item in rec.ranked:
            if item.lawyer_id in valid_ids and item.lawyer_id not in seen_ids:
                seen_ids.add(item.lawyer_id)
                card = dict(by_id[item.lawyer_id])
                card["reason"] = item.reason
                ranked_cards.append(card)
        for c in top_pool:
            if c["lawyer_id"] not in seen_ids:
                card = dict(c)
                card["reason"] = f"متخصص في {', '.join(c['practice_areas'])} ومتاح لخدمة {service_label}."
                ranked_cards.append(card)
        intro_msg = rec.message
    except Exception:
        logger.warning("Recommendation LLM failed, using deterministic ranking", exc_info=True)
        ranked_cards = []
        intro_msg = f"بناءً على مشكلتك ({service_label})، هذه كل الترشيحات المتاحة المطابقة لبحثك:"

    if not ranked_cards:
        for c in top_pool:
            card = dict(c)
            card["reason"] = f"متخصص في {', '.join(c['practice_areas'])} ومتاح لخدمة {service_label}."
            ranked_cards.append(card)

    prefix = recommendation_prefix(case, widen_jurisdiction=widen_j)
    full_msg = f"{prefix}{intro_msg}".strip()

    directive = UIDirective(
        action=UIAction.SHOW_LAWYER_CARDS,
        payload={
            "message": full_msg,
            "service_type": service_enum or ServiceType.CONSULTATION.value,
            "service_label_ar": service_label,
            "lawyers": ranked_cards[: settings.max_candidates],
        },
        suggested_replies=[f"أختار {c['name']}" for c in ranked_cards[:3]],
    ).model_dump(mode="json")

    return {
        "messages": [AIMessage(content=full_msg)],
        "candidates": ranked_cards[: settings.max_candidates],
        "directive": directive,
        "stage": "selecting",
    }


async def selection_node(state: AgentState) -> dict[str, Any]:
    """Handle lawyer selection, candidate questions, or case refinement; create Order + PaymentIntent deterministically."""
    user_text = _last_user_text(state.get("messages") or [])
    candidates = state.get("candidates") or []
    case = dict(state.get("case") or {})

    # Fast deterministic match if the client sends an exact lawyer_id
    chosen_id: str | None = None
    for c in candidates:
        if c["lawyer_id"] in user_text or c["name"] in user_text:
            chosen_id = c["lawyer_id"]
            break

    if chosen_id:
        intent = SelectionIntent(intent="select", lawyer_id=chosen_id)
    else:
        intent = await invoke_structured(
            [
                SystemMessage(content=SELECTION_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"المرشحون:\n{json.dumps(candidates, ensure_ascii=False)}\n"
                        f"رسالة العميل:\n{user_text}"
                    )
                ),
            ],
            SelectionIntent,
            temperature=0.0,
        )

    if intent.intent == "refine_case":
        return await intake_node({**state, "stage": "intake"})

    if intent.intent == "select" and intent.lawyer_id:
        lawyer = lawyers_repo.get(intent.lawyer_id)
        if lawyer:
            service = str(case.get("service_type") or ServiceType.CONSULTATION.value)
            client_currency = case.get("currency")
            fee = fees.calculate(lawyer, service=service, hours=1.0, currency=client_currency)
            thread_id = state.get("thread_id") or "default"
            user_id = state.get("user_id") or "anonymous"

            order = orders_repo.create_pending(
                key=f"{thread_id}:{lawyer.id}:{service}",
                user_id=user_id,
                lawyer={
                    "lawyer_id": lawyer.id,
                    "name": lawyer.name,
                    "headline": lawyer.headline,
                    "photo_url": lawyer.photo_url,
                },
                case_summary=case.get("summary") or "استشارة قانونية",
                fee=fee,
            )
            pi = await payments.create_intent(
                order["order_id"],
                fee["total_minor"],
                fee["currency"],
            )
            order = orders_repo.set_payment_intent(order["order_id"], pi["payment_intent_id"]) or order

            msg = f"تم اختيار المحامي {lawyer.name}. يمكنك الآن إتمام الدفع لتأكيد الحجز."
            directive = UIDirective(
                action=UIAction.SHOW_CHECKOUT,
                payload={
                    "message": msg,
                    "order": order,
                    "payment": pi,
                },
                input_enabled=False,
            ).model_dump(mode="json")

            return {
                "messages": [AIMessage(content=msg)],
                "selected_lawyer_id": lawyer.id,
                "order": order,
                "directive": directive,
                "stage": "checkout",
            }

    if intent.intent == "ask_question" and intent.lawyer_id:
        details = await lawyer_details_impl(intent.lawyer_id, user_text)
        if details:
            msg = (
                f"معلومات عن {details['name']}: {details['headline']} — "
                f"التقييم: {details['rating']}، التخصصات: {', '.join(details['practice_areas'])}. "
                "هل ترغب في اختياره أم تفضل محامياً آخر من القائمة؟"
            )
            directive = UIDirective(
                action=UIAction.SHOW_LAWYER_CARDS,
                payload={"message": msg, "lawyers": candidates},
                suggested_replies=[f"أختار {c['name']}" for c in candidates[:3]],
            ).model_dump(mode="json")
            return {
                "messages": [AIMessage(content=msg)],
                "directive": directive,
                "stage": "selecting",
            }

    msg = "من فضلك اختر أحد المحامين الثلاثة من القائمة أو أخبرني إذا كنت تريد تعديل معايير البحث."
    directive = UIDirective(
        action=UIAction.SHOW_LAWYER_CARDS,
        payload={"message": msg, "lawyers": candidates},
        suggested_replies=[f"أختار {c['name']}" for c in candidates[:3]],
    ).model_dump(mode="json")
    return {
        "messages": [AIMessage(content=msg)],
        "directive": directive,
        "stage": "selecting",
    }
