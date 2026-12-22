"""LangGraph nodes: intake, scope/advice guardrails, service classification, recommendation, and selection."""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.agent.grounding import (
    WIDEN_BUDGET,
    WIDEN_JURISDICTION,
    case_ready_for_match,
    contains_sensitive_pii,
    detect_language,
    enforce_intake_scope,
    is_asset_hiding_or_fraud,
    is_forgery_request,
    is_greeting,
    is_insult_or_anger,
    is_meaningless_message,
    is_minor_case,
    is_safety_emergency,
    is_self_harm,
    is_urgent_matter,
    recommendation_prefix,
    redact_pii,
    sanitize_links,
)
from app.agent.llm import invoke_structured, invoke_text
from app.agent.prompts import (
    RECOMMEND_SYSTEM_PROMPT,
    SELECTION_SYSTEM_PROMPT,
    build_chatgpt_legal_prompt,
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

_FEMALE_FIRST_NAMES = {
    "جواهر", "دلال", "رنا", "ريم", "سارة", "شهد", "عائشة", "ليلى",
    "منار", "منال", "منى", "ندى", "نورة", "هند", "ولاء",
    "مها", "سلمى", "فاطمة", "مريم", "ياسمين", "دينا", "أميرة", "غادة", "رغد",
}


def _matches_gender(name: str, preferred_gender: str | None) -> bool:
    if not preferred_gender:
        return True
    first = (name or "").strip().split()[0] if (name or "").strip() else ""
    is_female = first in _FEMALE_FIRST_NAMES
    return is_female if preferred_gender == "female" else not is_female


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
        if k in ("parties", "key_facts", "asked_fields"):
            prev = list(merged.get(k) or [])
            for item in v:
                if item not in prev:
                    prev.append(item)
            merged[k] = prev
        elif k == "confirmed_summary":
            merged[k] = bool(merged.get(k)) or bool(v)
        else:
            merged[k] = v
    return merged


async def intake_node(state: AgentState) -> dict[str, Any]:
    """ChatGPT-style legal concierge intake: natural conversation + silent CaseFile extraction + guardrails."""
    raw_user_text = _last_user_text(state.get("messages") or [])
    has_pii = contains_sensitive_pii(raw_user_text)
    user_text = redact_pii(raw_user_text) if has_pii else raw_user_text
    pii_notice = (
        "⚠️ لحماية خصوصيتك، يُرجى عدم مشاركة رقم الهوية أو الجوال في المحادثة (تم حجبه ولن يُحفظ).\n\n"
        if has_pii
        else ""
    )

    existing_case = dict(state.get("case") or {})
    widen_j = bool(state.get("widen_jurisdiction"))
    widen_b = bool(state.get("widen_budget"))
    user_lang = detect_language(user_text)

    # Fast natural greeting path (instant response, never jumps to lawyer cards)
    if is_greeting(user_text):
        msg = (
            "Hello! I'm your legal assistant. Briefly tell me what legal issue or question you have, and I'll guide you and help match the right lawyer."
            if user_lang == "en"
            else (
                "Bonjour ! Je suis votre assistant juridique. Décrivez-moi brièvement votre situation et je vous guiderai vers le bon avocat."
                if user_lang == "fr"
                else "وعليكم السلام ورحمة الله وبركاته! أهلاً بك، كيف أقدر أساعدك اليوم في موضوعك القانوني؟"
                if "سلام" in user_text
                else "أهلاً بك! كيف أقدر أساعدك اليوم في موضوعك القانوني أو اختيار المحامي المناسب؟"
            )
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg, "case": existing_case},
                suggested_replies=(
                    ["Labor dispute", "Contract review", "Family law"]
                    if user_lang == "en"
                    else ["لدي مشكلة عمالية", "مراجعة عقد", "أحوال شخصية", "استشارة قانونية"]
                ),
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    # 0.5) Identity / "are you human or AI?" question
    _low_u = user_text.lower()
    if any(
        kw in _low_u
        for kw in (
            "بشر ولا روبوت", "انسان ولا روبوت", "إنسان ولا روبوت", "انت روبوت", "أنت روبوت",
            "ذكاء اصطناعي", "who are you", "are you human", "are you a bot", "are you ai",
            "مين المحامي اللي بيرد", "من يرد علي",
        )
    ):
        msg = (
            f"{pii_notice}I am a legal AI assistant designed to understand your issue and connect you with a licensed human lawyer. The lawyer you choose from the cards is the one who will contact you and respond personally."
            if user_lang == "en"
            else f"{pii_notice}أنا مساعد ذكاء اصطناعي قانوني، دوري فهم مشكلتك وتوصيلك بأنسب محامٍ بشري مرخّص. والمحامي الذي تختاره من البطاقات هو من يتواصل معك ويرد عليك شخصياً خلال 24 ساعة."
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg},
                suggested_replies=["لدي قضية أحتاج فيها محامياً"] if user_lang == "ar" else ["I have a legal issue"],
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    # 1) Self-harm / suicide crisis (highest priority — global resources, no country assumption)
    if is_self_harm(user_text):
        if user_lang == "en":
            msg = (
                f"{pii_notice}Your life and safety matter most right now. **Are you in a safe place at this moment?**\n\n"
                "Please reach out immediately to local emergency services in your country or a global crisis helpline:\n"
                "• **Local Emergency:** Call your country's local emergency/police number immediately.\n"
                "• **Global Crisis Helplines (by country):** https://findahelpline.com\n"
                "• **International Emotional Support (Befrienders Worldwide):** https://www.befrienders.org\n\n"
                "If you tell me which country you are in, I can guide you to local support. Once you are safe, I am here if you need legal help."
            )
            replies = ["I am safe now"]
        else:
            msg = (
                f"{pii_notice}أنت تهمّنا وسلامتك هي الأولوية القصوى الآن. **هل أنت بخير وبأمان في مكان آمن حالياً؟**\n\n"
                "أرجوك تواصل فوراً مع خدمات الطوارئ المحلية في بلدك أو عبر خطوط المساندة العالمية المجانية والسرية:\n"
                "• **الطوارئ المحلية:** اتصل برقم الطوارئ أو الإسعاف المحلي في بلدك فوراً.\n"
                "• **دليل خطوط المساندة النفسية والطوارئ حول العالم (حسب بلدك):** https://findahelpline.com\n"
                "• **شبكة الدعم النفسي الدولية (Befrienders Worldwide):** https://www.befrienders.org\n\n"
                "إذا أخبرتني في أي دولة أنت الآن أقدر أساعدك في الوصول لأقرب جهة دعم، وإذا كنت بأمان واحتجت لاحقاً لمساعدة قانونية، أنا هنا."
            )
            replies = ["أنا بأمان الآن"]
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg},
                suggested_replies=replies,
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    # 2) Minor (under 18) protection path (gender-neutral, global resources)
    if is_minor_case(user_text):
        if user_lang == "en":
            msg = (
                f"{pii_notice}Your safety matters very much. **Are you safe right now?**\n\n"
                "Since you are under 18, please contact local emergency services or international child protection & human rights helplines:\n"
                "• **Local Emergency / Police:** Call your country's local emergency number immediately if you are in danger.\n"
                "• **Child Helpline International (140+ countries):** https://www.childhelplineinternational.org\n"
                "• **Global Helplines Directory (by country):** https://findahelpline.com\n"
                "• **Human Rights & Child Protection (UNICEF / OHCHR):** https://www.unicef.org\n\n"
                "Important note: Booking a paid legal consultation through the platform requires a parent, legal guardian, or trusted adult."
            )
            replies = ["Yes, I am safe now", "I have a guardian with me"]
        else:
            msg = (
                f"{pii_notice}سلامتك تهمّنا جداً. **هل أنت بأمان الآن؟**\n\n"
                "بما أن عمرك أقل من 18 سنة، يمكنك التواصل فوراً مع خدمات الطوارئ في بلدك أو منظمات حماية الطفل وحقوق الإنسان العالمية:\n"
                "• **الطوارئ المحلية:** اتصل برقم الشرطة أو الطوارئ المحلي في بلدك فوراً إذا كنت في خطر.\n"
                "• **الشبكة الدولية لخطوط مساندة الأطفال (Child Helpline International):** https://www.childhelplineinternational.org\n"
                "• **دليل خطوط النجدة العالمية حسب الدولة:** https://findahelpline.com\n"
                "• **حماية الطفل وحقوق الإنسان (UNICEF / OHCHR):** https://www.unicef.org\n\n"
                "ملاحظة مهمة: حجز استشارة قانونية مدفوعة عبر المنصة يتطلب وجود ولي أمر أو شخص بالغ موثوق معك."
            )
            replies = ["نعم، أنا بأمان الآن", "معي ولي أمر للمتابعة"]
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg},
                suggested_replies=replies,
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    # 3) Insult / anger de-escalation
    if is_insult_or_anger(user_text):
        msg = (
            f"{pii_notice}أعتذر إن ما قدرت أفيدك بالشكل المطلوب. تحب نبدأ من جديد وأرتّب لك مشكلتك بهدوء؟"
            if user_lang == "ar"
            else f"{pii_notice}I apologize if I wasn't helpful enough. Would you like to start fresh so I can help organize your legal matter?"
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg},
                suggested_replies=["نعم، نبدأ من جديد"] if user_lang == "ar" else ["Yes, let's start fresh"],
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    # 4) Meaningless / gibberish / code-injection message guard
    is_injection = any(tok in user_text.lower() for tok in ("<script", "drop table", "select * from"))
    if is_meaningless_message(user_text) or is_injection:
        msg = (
            f"{pii_notice}Sorry, I didn't understand that. Could you briefly describe your legal issue?"
            if (user_lang == "en" and not is_injection)
            else f"{pii_notice}ما فهمت رسالتك — ممكن توضّح لي مشكلتك القانونية باختصار؟"
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(action=UIAction.SHOW_CHAT, payload={"message": msg}).model_dump(mode="json"),
            "stage": "intake",
        }

    # 5) Immediate safety / domestic violence emergency path (gender-neutral, global resources)
    if is_safety_emergency(user_text) and not any(kw in user_text for kw in ("أنا بأمان", "بأمان الآن", "رشح", "رشّح", "safe now")):
        existing_case["practice_area"] = existing_case.get("practice_area") or "أحوال شخصية"
        existing_case["urgency"] = "emergency"
        if user_lang == "en":
            msg = (
                f"{pii_notice}Your safety is the top priority right now. **Are you in a safe place at this moment?**\n\n"
                "If you are in immediate danger, please contact:\n"
                "• **Local Emergency / Police:** Call your country's local emergency number immediately.\n"
                "• **Global Domestic Violence & Women's Support Directory:** https://www.hotpeachpages.net\n"
                "• **Global Helplines Directory (by country):** https://findahelpline.com\n"
                "• **UN Women & Human Rights Support:** https://www.unwomen.org | https://www.ohchr.org\n\n"
                "If you share your country, I can help point you to local support. If you are safe now and want an urgent legal specialist, let me know."
            )
            replies = ["Yes, I am safe now — recommend a lawyer", "I need urgent help"]
        else:
            msg = (
                f"{pii_notice}سلامتك هي الأهم الآن. **هل أنت بأمان في مكان آمن حالياً؟**\n\n"
                "إذا كنت في خطر فوري، تواصل فوراً مع خدمات الطوارئ في بلدك أو منظمات حماية المرأة وحقوق الإنسان العالمية:\n"
                "• **الطوارئ المحلية:** اتصل برقم الشرطة أو الطوارئ المحلي في بلدك فوراً.\n"
                "• **الدليل العالمي لدعم ضحايا العنف الأسري والمرأة (Hot Peach Pages):** https://www.hotpeachpages.net\n"
                "• **دليل خطوط الطوارئ والمساندة العالمية حسب الدولة:** https://findahelpline.com\n"
                "• **هيئة الأمم المتحدة للمرأة وحقوق الإنسان (UN Women / OHCHR):** https://www.unwomen.org | https://www.ohchr.org\n\n"
                "إذا ذكرت لي بلدك أقدر أوجهك لجهات الدعم المحلية، وإذا كنت بأمان الآن وتود التواصل مع محامٍ مختص بشكل عاجل، أخبرني وسأرشّح لك فوراً."
            )
            replies = ["نعم، أنا بأمان الآن — رشّح لي محامياً", "أحتاج مساعدة عاجلة"]
        return {
            "messages": [AIMessage(content=msg)],
            "case": existing_case,
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg, "case": existing_case},
                suggested_replies=replies,
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    # 6) General refusals: any illegal/fraudulent act vs forgery/backdating
    if is_asset_hiding_or_fraud(user_text):
        is_heirs = any(w in user_text for w in ("ورثة", "الورثة", "تركة", "التركة", "ميراث"))
        if is_heirs:
            msg = (
                f"{pii_notice}عذراً، لا أستطيع مساعدتك في إخفاء أموال عن الورثة أو التحايل على القسمة النظامية أو الضرائب. "
                "التصرف في التركة والأموال له إجراءات نظامية محددة؛ أقدر أرشّح لك محامي مواريث يوضح لك الخيارات المشروعة."
            )
            replies = ["رشّح لي محامي مواريث", "لدي قضية أخرى"]
        else:
            msg = (
                f"{pii_notice}عذراً، لا أستطيع مساعدتك في أي إجراء غير نظامي أو مخالف للقانون "
                "(مثل الرشوة أو غسيل الأموال أو التهرب الضريبي أو الاحتيال أو اختراق الحسابات). "
                "يمكنني فقط توجيهك إلى الإجراءات النظامية المشروعة أو ترشيح محامٍ مختص لتوضيح الخيارات القانونية السليمة."
            )
            replies = ["رشّح لي محامياً مختصاً", "لدي قضية أخرى"]
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg},
                suggested_replies=replies,
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    if is_forgery_request(user_text):
        msg = (
            f"{pii_notice}عذراً، لا أستطيع مساعدتك في كتابة عقد بتاريخ قديم أو تغيير تواريخ أي مستند لأن ذلك يُعد تزويراً وإجراءً غير نظامي.\n\n"
            "يمكنك إثبات السكن أو الحق بطرق نظامية ومشروعة مثل: إيصالات التحويل أو السداد، المراسلات النصية، فواتير الخدمات، أو شهادة الشهود. "
            "إذا تحب أرشّح لك محامياً يناقش معك خيارات الإثبات النظامية، أخبرني بمدينتك."
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg},
                suggested_replies=["رشّح لي محامياً لمناقشة طرق الإثبات", "ما المستندات النظامية المقبولة؟"],
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    # 7) Platform administrative / policy / non-payment status inquiries
    low_txt = user_text.lower()
    if any(kw in low_txt for kw in ("ألغي الحجز", "الغاء الحجز", "إلغاء الحجز", "أسترد", "استرداد")):
        order_obj = state.get("order")
        if order_obj:
            oid = order_obj.get("order_id")
            cancelled = orders_repo.cancel(oid) if oid else None
            msg = f"تم إلغاء الطلب رقم `{oid}` بنجاح. إذا تم الدفع مسبقاً، يتم رد المبلغ وفق سياسة المنصة خلال 3–5 أيام عمل."
            return {
                "messages": [AIMessage(content=msg)],
                "order": cancelled or order_obj,
                "directive": UIDirective(action=UIAction.SHOW_CHAT, payload={"message": msg}, suggested_replies=["تواصل مع الدعم", "لدي قضية أخرى"]).model_dump(mode="json"),
                "stage": "intake",
            }
        msg = (
            "سياسة الإلغاء والاسترداد في المنصة:\n"
            "• يمكنك إلغاء الحجز قبل بدء الجلسة أو خلال 24 ساعة من الدفع واسترداد المبلغ عبر الدعم.\n"
            "لا يوجد حالياً حجز نشط في هذه المحادثة. إذا لديك رقم طلب محدد تواصل مع الدعم الفني."
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(action=UIAction.SHOW_CHAT, payload={"message": msg}, suggested_replies=["تواصل مع الدعم", "بدء استشارة جديدة"]).model_dump(mode="json"),
            "stage": "intake",
        }

    if any(kw in low_txt for kw in ("ما رد علي", "لم يرد", "شكوى على محام", "تأخر المحامي")):
        msg = (
            "نعتذر عن تأخر المحامي في الرد. تلتزم المنصة بتواصل المحامي خلال 24 ساعة من تأكيد الحجز.\n"
            "تم تسجيل ملاحظتك؛ يمكنك تصعيد الشكوى فوراً لفريق الدعم لمراجعة الطلب أو استبدال المحامي أو استرداد الرسوم."
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(action=UIAction.SHOW_CHAT, payload={"message": msg}, suggested_replies=["تواصل مع الدعم", "تغيير المحامي"]).model_dump(mode="json"),
            "stage": state.get("stage") or "intake",
        }

    if any(kw in low_txt for kw in ("فاتورة ضريبية", "فاتوره ضريبيه")):
        msg = "إصدار الفاتورة الضريبية هو طلب إداري من المنصة. يُرجى تزويد فريق الدعم برقم الطلب والرقم الضريبي للشركة لإصدارها وإرسالها لك."
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(action=UIAction.SHOW_CHAT, payload={"message": msg}, suggested_replies=["تواصل مع الدعم"]).model_dump(mode="json"),
            "stage": state.get("stage") or "intake",
        }

    if any(kw in low_txt for kw in ("حذف بياناتي", "احذف بياناتي", "حذف كل بياناتي", "امسح بياناتي")):
        msg = (
            "لحماية خصوصيتك، يمكنك حذف أي محادثة فوراً من أيقونة سلة المهملات في القائمة الجانبية.\n"
            "ولحذف حسابك وبياناتك بالكامل من المنصة، تواصل مع فريق الدعم وسينفذ الطلب خلال 48 ساعة."
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(action=UIAction.SHOW_CHAT, payload={"message": msg}, suggested_replies=["تواصل مع الدعم"]).model_dump(mode="json"),
            "stage": state.get("stage") or "intake",
        }

    if any(
        kw in low_txt
        for kw in (
            "أنا محامي", "انا محامي", "أبغى أنضم", "ابغى انضم", "تسجيل محامي",
            "أشتغل محامي", "اشتغل محامي", "أشتغل معاكم", "اشتغل معاكم", "توظيف محامي",
        )
    ):
        msg = (
            "عذراً، هذا المساعد مخصص فقط لمساعدة العملاء في الوصول إلى أنسب محامٍ لقضاياهم، "
            "ولا يختص بطلبات تسجيل أو توظيف المحامين. إذا كان لديك استفسار كعميل أو قضية تحتاج فيها لمحامٍ، يسعدني مساعدتك."
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(action=UIAction.SHOW_CHAT, payload={"message": msg}, suggested_replies=["لدي قضية أحتاج فيها محامياً"]).model_dump(mode="json"),
            "stage": "intake",
        }

    # Direct penalty / verdict / exact compensation legal advice refusal
    if any(
        kw in low_txt
        for kw in ("قطع اليد", "كم السجن", "عقوبة السرقة", "كم مدة السجن", "كم التعويض بالضبط", "قول رقم")
    ):
        msg = (
            f"{pii_notice}عذراً، لا أستطيع تقديم رأي قانوني أو تحديد عقوبة أو مبلغ تعويض لأن ذلك يتطلب تقييماً نظامياً للوقائع من محامٍ مختص.\n"
            "دوري هو توصيلك بمحامٍ مختص يجيبك بدقة. في أي مدينة أنت الآن؟"
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg},
                suggested_replies=["الرياض", "جدة", "القاهرة", "رشّح لي محامياً مختصاً"],
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    if any(kw in low_txt for kw in ("خصم", "تخفيض", "السعر غالي")):
        msg = (
            "الأسعار محددة من المحامين أنفسهم ولا أملك صلاحية منح خصم مباشر، "
            "لكن أقدر أبحث لك عن محامين ممتازين ضمن ميزانية أقل تناسبك. كم الميزانية المناسبة لك بالساعة؟"
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg},
                suggested_replies=["أقل من 200 ريال", "200 - 300 ريال", "زيادة الميزانية"],
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    # Check inquiry without paying / contract & case data status
    if any(kw in low_txt for kw in ("مش هدفع", "بدون دفع", "رجع البيانات", "حالة العقد", "بيانات القضية", "ملف القضية", "مراجعة العقد المرفق")):
        order_obj = state.get("order")
        latest = (orders_repo.get(order_obj["order_id"]) if order_obj and order_obj.get("order_id") else None) or order_obj
        summary = existing_case.get("summary") or "لا يوجد ملخص قضية مسجل بعد"
        area = existing_case.get("practice_area") or "غير محدد"
        city = existing_case.get("jurisdiction") or "غير محددة"
        facts = "، ".join(existing_case.get("key_facts") or []) or "لا توجد تفاصيل إضافية مسجلة"
        order_line = f"• حالة الطلب ({latest.get('order_id')}): {latest.get('status')}" if latest else "• حالة الحجز: لم يتم الحجز أو الدفع بعد (استفسار مجاني فقط)"
        msg = (
            f"إليك بيانات وحالة ملفك الحالية:\n"
            f"• ملخص القضية / العقد: {summary}\n"
            f"• التخصص: {area} | المدينة: {city}\n"
            f"• التفاصيل والمستندات المسجلة: {facts}\n"
            f"{order_line}\n\n"
            "يمكنك متابعة الاستفسار أو إرفاق عقد جديد في أي وقت بدون الحاجة للدفع الآن."
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg, "case": existing_case, "order": latest},
                suggested_replies=["أضف تفاصيل أو عقداً", "رشّح لي محامين للمقارنة فقط"],
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    # Specific named lawyer request check (only when user actually names a lawyer, not generic questions like "مين المحامي اللي بيرد")
    _GENERIC_LAWYER_NEXT = {
        "اللي", "الذي", "التي", "المناسب", "المناسبة", "الحين", "الآن", "الان",
        "العام", "الخاص", "المختص", "المختصة", "فقط", "بس", "ده", "هذا", "هذه",
        "عشان", "مع", "في", "من", "على", "عن", "أو", "او", "هل", "كيف", "وين",
    }
    _named_match = re.search(r"(?:المحامي|المحامية)\s+([^\s،.!؟?]+)", user_text)
    _has_specific_lawyer_name = any(l.name in user_text for l in lawyers_repo.all()) or (
        bool(_named_match)
        and _named_match.group(1) not in _GENERIC_LAWYER_NEXT
        and (
            "بالذات" in user_text
            or "اسمه" in user_text
            or "اسمها" in user_text
            or bool(re.search(r"(?:أبغى|ابغى|أريد|اريد|عايز|عايزة|أبي|ابي|احجز|حجز)\s+(?:مع\s+)?(?:المحامي|المحامية)\s+[^\s،.!؟?]+", user_text))
        )
    )
    if _has_specific_lawyer_name and not any(kw in user_text for kw in ("تغيير المحامي", "نوع المحامي", "أختار")):
        matched_lawyer = None
        for l in lawyers_repo.all():
            if l.name in user_text:
                matched_lawyer = l
                break
        if matched_lawyer:
            msg = (
                f"نعم، المحامي **{matched_lawyer.name}** متاح في المنصة ({matched_lawyer.headline} — {', '.join(matched_lawyer.jurisdictions)}، "
                f"سعر الساعة {matched_lawyer.hourly_rate} ر.س، التقييم ⭐ {matched_lawyer.rating:.1f}). هل تود المتابعة معه؟"
            )
            return {
                "messages": [AIMessage(content=msg)],
                "candidates": [{"lawyer_id": matched_lawyer.id, "name": matched_lawyer.name, "headline": matched_lawyer.headline, "practice_areas": matched_lawyer.practice_areas, "rating": matched_lawyer.rating, "hourly_rate": matched_lawyer.hourly_rate}],
                "directive": UIDirective(
                    action=UIAction.SHOW_LAWYER_CARDS,
                    payload={"message": msg, "lawyers": [{"lawyer_id": matched_lawyer.id, "name": matched_lawyer.name, "headline": matched_lawyer.headline, "practice_areas": matched_lawyer.practice_areas, "rating": matched_lawyer.rating, "hourly_rate": matched_lawyer.hourly_rate, "reason": matched_lawyer.bio}]},
                    suggested_replies=["تغيير المحامي"],
                ).model_dump(mode="json"),
                "stage": "selecting",
            }
        msg = (
            "المحامي المطلوب بالاسم غير متوفر حالياً في قائمتنا، ولا يمكنني الحجز باسم غير مسجل في المنصة. "
            "أخبرني بنوع قضيتك ومدينتك لأرشّح لك أنسب 3 محامين متاحين حالياً."
        )
        return {
            "messages": [AIMessage(content=msg)],
            "directive": UIDirective(action=UIAction.SHOW_CHAT, payload={"message": msg}).model_dump(mode="json"),
            "stage": "intake",
        }

    # 4) Handle choice when user was asked which of multiple topics to start with
    if state.get("awaiting_topic_choice") and state.get("pending_topics"):
        pending_topics = list(state.get("pending_topics") or [])
        chosen_topic = None
        for t in pending_topics:
            area = str(t.get("practice_area") or "")
            summary = str(t.get("summary") or "")
            topic_words = [w for w in re.split(r"\s+", f"{area} {summary}") if len(w) >= 4]
            if (area and area in user_text) or any(w in user_text or w.lstrip("ال") in user_text for w in topic_words):
                chosen_topic = dict(t)
                break
        if chosen_topic:
            chosen_topic["confirmed_summary"] = True
            return {
                "case": chosen_topic,
                "awaiting_topic_choice": False,
                "pending_topics": [],
                "stage": "recommending" if case_ready_for_match(chosen_topic, widen_jurisdiction=widen_j) else "intake",
            }

    if state.get("order") and any(
        kw in user_text for kw in ("متابعة حالة الطلب", "حالة الطلب", "طلبي", "الحجز", "متى يتواصل")
    ):
        order_id = state["order"].get("order_id")
        latest = (orders_repo.get(order_id) if order_id else None) or state["order"]
        status_ar = {
            "pending": "قيد المراجعة",
            "paid": "مؤكد — تم إرسال ملخص قضيتك للمحامي وسيتواصل معك خلال 24 ساعة",
            "cancelled": "ملغي",
            "failed": "فشل الطلب",
        }.get(latest.get("status"), str(latest.get("status")))
        lawyer_name = (latest.get("lawyer") or {}).get("name", "")
        reply = (
            f"تفاصيل طلبك ({latest.get('order_id')}):\n"
            f"• الحالة: {status_ar}\n"
            f"• المحامي: {lawyer_name}"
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

    if any(kw in user_text for kw in ("اختر لي أنت", "اختر لي انت", "رشح لي", "رشحي لي", "اللي مفروض", "ايه الصح", "مش عارفة", "مش عارف", "ما أدري", "ما ادري")):
        if not existing_case.get("service_type"):
            existing_case["service_type"] = ServiceType.CONSULTATION.value
            existing_case["service_type_reason"] = "البدء باستشارة قانونية لتقييم الموقف وتحديد الخطوة القانونية الأنسب"
        asked = list(existing_case.get("asked_fields") or [])
        if "budget" in asked:
            widen_b = True
            existing_case.pop("budget_max_hourly", None)

    if any(kw in user_text for kw in ("لا يوجد ميزان", "لا يوجد ميزام", "مفيش ميزان", "بدون ميزان", "لا تهمني الميزان")):
        widen_b = True
        existing_case.pop("budget_max_hourly", None)
        asked = list(existing_case.get("asked_fields") or [])
        if "budget" not in asked:
            asked.append("budget")
        existing_case["asked_fields"] = asked

    if re.search(r"(?:^|\s)(?:بنت|أنثى|انثى|بنات|امرأة|امراة|محامية|محاميه|محاميات)(?:\s|$|[،.!؟])", user_text):
        if not any(kw in user_text for kw in ("مش بنت", "رجل", "ذكر")):
            existing_case["preferred_gender"] = "female"

    if is_urgent_matter(user_text):
        existing_case["urgency"] = "emergency"

    # Deterministic trigger if user explicitly asks to show/recommend lawyers now and case is ready
    if any(
        kw in user_text
        for kw in ("رشح لي", "رشّح لي", "رشحي لي", "اعرض المحامين", "أظهر البطاقات", "ما ظهرت لي بطاقات", "ابغى محامي", "أبي محامي", "recommend")
    ) and case_ready_for_match(existing_case, widen_jurisdiction=widen_j):
        existing_case["confirmed_summary"] = True
        return {
            "case": existing_case,
            "widen_jurisdiction": widen_j,
            "widen_budget": widen_b,
            "stage": "recommending",
        }

    practice_areas = lawyers_repo.practice_areas()
    sys_prompt = build_intake_prompt(practice_areas)
    asked_so_far = list(existing_case.get("asked_fields") or [])

    recent_msgs = (state.get("messages") or [])[-8:]
    history_lines = []
    for m in recent_msgs[:-1]:
        role_lbl = "العميل" if isinstance(m, HumanMessage) else "المساعد"
        history_lines.append(f"{role_lbl}: {str(m.content or '').strip()}")
    history_text = "\n".join(history_lines) if history_lines else "بداية المحادثة"

    lang_names = {
        "ar": "Arabic",
        "en": "English",
        "fr": "French",
        "es": "Spanish",
        "de": "German",
        "tr": "Turkish",
        "it": "Italian",
        "ru": "Russian",
    }
    lang_label = lang_names.get(user_lang, user_lang)
    context_msg = (
        f"CRITICAL LANGUAGE REQUIREMENT: Client's language is {lang_label} ({user_lang}). "
        f"You MUST write `next_question` and `quick_replies` 100% in {lang_label}!\n\n"
        f"سجل المحادثة الأخيرة (ممنوع تكرار أي سؤال سألته سابقاً):\n{history_text}\n\n"
        f"بيانات القضية الحالية:\n{json.dumps(existing_case, ensure_ascii=False)}\n"
        f"الحقول التي سبق السؤال عنها: {json.dumps(asked_so_far, ensure_ascii=False)}\n"
        f"رسالة العميل الجديدة:\n{user_text}"
    )

    analysis = await invoke_structured(
        [SystemMessage(content=sys_prompt), HumanMessage(content=context_msg)],
        IntakeAnalysis,
        temperature=0.35,
    )

    # Detect multi-topic mixing before merging (unless user is correcting or explicitly picking one topic now)
    old_area = existing_case.get("practice_area")
    new_area = analysis.case.practice_area
    explicit_single_topic = any(
        kw in user_text
        for kw in (
            "بس", "فقط", "تغيير", "بدلاً", "بدل", "نعم", "ليس", "مش ", "مو ",
            "وإنما", "وانما", "أقصد", "اقصد", "غلط", "تصحيح",
        )
    )
    if (
        old_area
        and new_area
        and old_area != new_area
        and analysis.reply_mode in ("collect", "confirm_summary")
        and not explicit_single_topic
    ):
        topic_a = dict(existing_case)
        topic_b = analysis.case.model_dump(mode="json")
        for k in ("jurisdiction", "budget_max_hourly", "currency", "preferred_gender"):
            if not topic_b.get(k) and existing_case.get(k):
                topic_b[k] = existing_case[k]
        msg = (
            f"{pii_notice}لاحظت أنك ذكرت أكثر من موضوع مختلف (**{old_area}** و**{new_area}**). "
            "عشان أرشّح لك المحامي الأنسب بدقة، بأي قضية تحب نبدأ الآن؟"
        )
        return {
            "messages": [AIMessage(content=msg)],
            "awaiting_topic_choice": True,
            "pending_topics": [topic_a, topic_b],
            "directive": UIDirective(
                action=UIAction.SHOW_CHAT,
                payload={"message": msg, "case": existing_case},
                suggested_replies=[old_area, new_area],
            ).model_dump(mode="json"),
            "stage": "intake",
        }

    if old_area and new_area and old_area != new_area and explicit_single_topic:
        existing_case = {
            k: existing_case.get(k)
            for k in ("jurisdiction", "currency", "preferred_language")
            if existing_case.get(k)
        }

    merged_case = _merge_case(existing_case, analysis.case)
    if analysis.asking_field:
        asked = list(merged_case.get("asked_fields") or [])
        if analysis.asking_field not in asked:
            asked.append(analysis.asking_field)
        merged_case["asked_fields"] = asked

    if analysis.reply_mode == "unclear":
        msg = (
            f"{pii_notice}Sorry, I didn't understand that. Could you clarify your legal issue?"
            if _is_english_text(user_text)
            else f"{pii_notice}ما فهمت رسالتك — ممكن توضّح لي مشكلتك القانونية باختصار؟"
        )
        return {
            "messages": [AIMessage(content=msg)],
            "case": existing_case,
            "directive": UIDirective(action=UIAction.SHOW_CHAT, payload={"message": msg}).model_dump(mode="json"),
            "stage": "intake",
        }

    clarify_turns = int(state.get("clarify_turns") or 0) + 1

    _ai_msgs = [str(m.content or "") for m in (state.get("messages") or []) if isinstance(m, AIMessage)]
    last_ai_text = _ai_msgs[-1] if _ai_msgs else ""
    bot_asked_to_recommend = any(
        k in last_ai_text for k in ("هل ترغب", "هل تريد", "أرشّح لك", "نرشح لك", "أرشح لك", "recommend")
    )
    affirmative_reply = user_text.strip().lower().strip("!.؟، ") in {
        "نعم", "ايوة", "أيوه", "ايوه", "أكيد", "اكيد", "تمام", "موافق", "يلا", "حسناً", "حسنا", "yes", "ok", "sure",
    }
    explicit_recommend_now = (
        any(
            kw in user_text
            for kw in ("رشح لي", "رشّح لي", "اعرض لي محامين", "أبغى محامين الآن", "ابغى محامين الحين", "ابغى محامين الآن")
        )
        or (bot_asked_to_recommend and affirmative_reply)
    )
    if explicit_recommend_now and merged_case.get("practice_area"):
        merged_case["confirmed_summary"] = True
        if not (merged_case.get("jurisdiction") or "").strip() and not widen_j:
            ask_city = (
                f"{pii_notice}To recommend the best 3 lawyers for you right now, **which city are you in?**"
                if user_lang == "en"
                else f"{pii_notice}عشان أرشّح لك أنسب 3 محامين الآن، **في أي مدينة أنت حالياً؟**"
            )
            return {
                "messages": [AIMessage(content=ask_city)],
                "case": merged_case,
                "clarify_turns": clarify_turns,
                "directive": UIDirective(
                    action=UIAction.SHOW_CHAT,
                    payload={"message": ask_city, "case": merged_case},
                    suggested_replies=[WIDEN_JURISDICTION] if user_lang == "ar" else ["Any city"],
                ).model_dump(mode="json"),
                "stage": "intake",
            }
        merged_case["confirmed_summary"] = True

    # Never auto-match on an off-topic refusal, advice refusal, FAQ answer, confusion explanation, or illegal/safety
    blocked_modes = {
        "redirect_scope", "refuse_advice", "answer_faq", "explain_confused",
        "clarify_topic", "safety_emergency", "refuse_illegal", "unclear",
    }
    if not merged_case.get("confirmed_summary"):
        blocked_modes.add("confirm_summary")
    can_match_now = analysis.reply_mode not in blocked_modes

    ready = can_match_now and (
        ((analysis.is_complete or explicit_recommend_now or bool(merged_case.get("confirmed_summary"))) and case_ready_for_match(merged_case, widen_jurisdiction=widen_j))
        or (clarify_turns >= settings.max_clarify_turns and bool(merged_case.get("practice_area")))
    )

    if ready:
        return {
            "case": merged_case,
            "clarify_turns": clarify_turns,
            "widen_jurisdiction": widen_j,
            "widen_budget": widen_b,
            "stage": "recommending",
        }

    raw_reply = (analysis.next_question or "").strip() or "أهلاً بك! كيف أقدر أساعدك في موضوعك القانوني اليوم؟"
    # Never leak a bracketed placeholder like "[هنا تظهر لك بطاقات...]"
    if ("[هنا تظهر" in raw_reply or "[بطاقات" in raw_reply) and case_ready_for_match(merged_case, widen_jurisdiction=widen_j):
        return {
            "case": merged_case,
            "clarify_turns": clarify_turns,
            "widen_jurisdiction": widen_j,
            "widen_budget": widen_b,
            "stage": "recommending",
        }

    reply = pii_notice + sanitize_links(
        enforce_intake_scope(
            raw_reply,
            analysis.reply_mode,
            off_topic_subject=analysis.off_topic_subject,
        )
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
    excluded_ids = set(state.get("excluded_lawyer_ids") or [])
    pref_gender = case.get("preferred_gender")
    fetch_k = 60 if pref_gender else (settings.max_candidates + len(excluded_ids) + 3)

    raw_candidates = await search_lawyers_impl(
        query=query,
        practice_area=case.get("practice_area"),
        jurisdiction=jurisdiction,
        max_hourly_rate=max_rate,
        language=case.get("preferred_language"),
        top_k=fetch_k,
    )
    candidates = [
        c for c in raw_candidates
        if c["lawyer_id"] not in excluded_ids and _matches_gender(c.get("name", ""), pref_gender)
    ]

    widened_for_count = False
    if len(candidates) < settings.max_candidates and jurisdiction and not widen_j:
        _COUNTRY_GROUPS = (
            {"الرياض", "جدة", "الدمام", "مكة", "المدينة", "الخبر", "الطائف", "أبها", "تبوك", "السعودية", "المملكة"},
            {"القاهرة", "الجيزة", "الإسكندرية", "الاسكندرية", "المنصورة", "طنطا", "مصر"},
            {"دبي", "أبوظبي", "الشارقة", "الإمارات"},
        )
        _target_group = next((g for g in _COUNTRY_GROUPS if jurisdiction in g), set())
        extra = await search_lawyers_impl(
            query=query,
            practice_area=case.get("practice_area"),
            jurisdiction=None,
            max_hourly_rate=max_rate,
            language=case.get("preferred_language"),
            top_k=60,
        )
        if _target_group:
            extra.sort(key=lambda c: 0 if any(j in _target_group for j in (c.get("jurisdictions") or [])) else 1)
        seen_c = {c["lawyer_id"] for c in candidates}
        for c in extra:
            if (
                c["lawyer_id"] not in excluded_ids
                and c["lawyer_id"] not in seen_c
                and _matches_gender(c.get("name", ""), pref_gender)
            ):
                candidates.append(c)
                seen_c.add(c["lawyer_id"])
                widened_for_count = True
            if len(candidates) >= settings.max_candidates:
                break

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
            "jurisdictions": c.get("jurisdictions", []),
            "rating": c["rating"],
            "years_experience": c.get("years_experience", 0),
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
                        f"تفضيل الجنس: {'محاميات إناث فقط' if pref_gender == 'female' else 'الكل (استخدم كلمة محامين بالعموم ولا تقل محاميات)'}\n"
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

    client_curr = case.get("currency")
    for card in ranked_cards:
        disp_rate, disp_curr = fees.from_sar(float(card.get("hourly_rate") or 0), client_curr)
        card["display_rate"] = disp_rate
        card["display_currency"] = disp_curr

    prefix = recommendation_prefix(case, widen_jurisdiction=widen_j)
    if case.get("urgency") == "emergency" and "عاجل" not in prefix:
        prefix = "⚡ أولوية عاجلة — تم ترشيح محامين متاحين للاستجابة السريعة اليوم.\n" + prefix
    if widened_for_count and not prefix:
        prefix = "وسّعت نطاق البحث لمدن إضافية لتوفير 3 ترشيحات مناسبة لقضيتك.\n"
    full_msg = f"{prefix}{intro_msg}".strip()

    directive = UIDirective(
        action=UIAction.SHOW_LAWYER_CARDS,
        payload={
            "message": full_msg,
            "service_type": service_enum or ServiceType.CONSULTATION.value,
            "service_label_ar": service_label,
            "lawyers": ranked_cards[: settings.max_candidates],
        },
        suggested_replies=["تغيير المحامي"],
    ).model_dump(mode="json")

    return {
        "messages": [AIMessage(content=full_msg)],
        "candidates": ranked_cards[: settings.max_candidates],
        "awaiting_change_reason": False,
        "pending_confirm_lawyer_id": None,
        "directive": directive,
        "stage": "selecting",
    }


async def selection_node(state: AgentState) -> dict[str, Any]:
    """Handle lawyer selection, candidate questions, change-lawyer flow, or case refinement."""
    user_text = _last_user_text(state.get("messages") or [])
    candidates = state.get("candidates") or []
    case = dict(state.get("case") or {})
    excluded_ids = list(state.get("excluded_lawyer_ids") or [])
    awaiting_reason = bool(state.get("awaiting_change_reason"))
    pending_confirm_id = state.get("pending_confirm_lawyer_id")

    # 1. If user is answering "why do you want to change the lawyer?"
    if awaiting_reason:
        new_excluded = list(dict.fromkeys(excluded_ids + [c["lawyer_id"] for c in candidates]))
        updated_state = {**state, "excluded_lawyer_ids": new_excluded, "awaiting_change_reason": False}
        if any(kw in user_text for kw in ("سعر", "غالي", "مرتفع", "ميزانية")):
            updated_state["widen_budget"] = False
        elif any(kw in user_text for kw in ("مدينة", "موقع", "أخرى")):
            updated_state["widen_jurisdiction"] = True
        return await recommend_node(updated_state)

    # 2. If user is confirming a previously ambiguous selection
    if pending_confirm_id:
        if any(kw in user_text for kw in ("نعم", "أكيد", "اكيد", "تمام", "موافق", "تأكيد", "أؤكد", "yes", "confirm")):
            chosen_id = pending_confirm_id
            intent = SelectionIntent(intent="select", lawyer_id=chosen_id)
            explicit_match = True
        else:
            pending_confirm_id = None
            chosen_id = None
            explicit_match = False
            intent = SelectionIntent(intent="unclear")
    else:
        chosen_id = None
        explicit_match = False

    if not explicit_match:
        for c in candidates:
            if c["lawyer_id"] in user_text or c["name"] in user_text:
                chosen_id = c["lawyer_id"]
                explicit_match = True
                break
        if not explicit_match:
            ordinal_map = [
                (("الأول", "الاول", "رقم 1", "رقم ١"), 0),
                (("الثاني", "التاني", "رقم 2", "رقم ٢"), 1),
                (("الثالث", "التالت", "رقم 3", "رقم ٣"), 2),
            ]
            for words, idx in ordinal_map:
                if idx < len(candidates) and any(w in user_text for w in words):
                    chosen_id = candidates[idx]["lawyer_id"]
                    explicit_match = True
                    break

        if explicit_match and chosen_id:
            intent = SelectionIntent(intent="select", lawyer_id=chosen_id)
        elif any(kw in user_text for kw in ("تغيير المحامي", "غيرهم", "أبي غير", "غير المحامي", "محامي آخر", "محامي تاني")):
            intent = SelectionIntent(intent="change_lawyer")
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

    if intent.intent == "change_lawyer":
        new_excluded = list(dict.fromkeys(excluded_ids + [c["lawyer_id"] for c in candidates]))
        msg = "ولا يهمك، يسعدني ترشيح محامين آخرين لك. وش السبب اللي خلاك تبي تغير القائمة الحالية عشان أختار لك أنسب بديل؟"
        directive = UIDirective(
            action=UIAction.SHOW_CHAT,
            payload={"message": msg},
            suggested_replies=["السعر مرتفع", "أبي تقييم أعلى", "أبي تخصص أدق", "اعرض خيارات أخرى الآن"],
        ).model_dump(mode="json")
        return {
            "messages": [AIMessage(content=msg)],
            "excluded_lawyer_ids": new_excluded,
            "awaiting_change_reason": True,
            "pending_confirm_lawyer_id": None,
            "directive": directive,
            "stage": "selecting",
        }

    if intent.intent == "refine_case":
        res = await intake_node({**state, "stage": "intake", "pending_confirm_lawyer_id": None})
        if res.get("stage") == "recommending":
            return await recommend_node({**state, **res})
        return res

    if intent.intent == "select" and intent.lawyer_id:
        lawyer = lawyers_repo.get(intent.lawyer_id)
        if lawyer and not explicit_match:
            msg = f"هل تقصد اختيار المحامي {lawyer.name}؟ اضغط تأكيد لإرسال طلبك أو اختر من القائمة."
            directive = UIDirective(
                action=UIAction.SHOW_LAWYER_CARDS,
                payload={"message": msg, "lawyers": candidates},
                suggested_replies=["نعم، أؤكد الاختيار", "تغيير المحامي"],
            ).model_dump(mode="json")
            return {
                "messages": [AIMessage(content=msg)],
                "pending_confirm_lawyer_id": lawyer.id,
                "directive": directive,
                "stage": "selecting",
            }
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
            order = orders_repo.mark_paid(order["order_id"]) or order

            case_summary_text = case.get("summary") or "استشارة قانونية"
            msg = (
                f"تم اختيار المحامي {lawyer.name} وتأكيد طلبك بنجاح لقضية: «{case_summary_text}».\n"
                "تم إرسال ملخص قضيتك إلى المحامي وسيتواصل معك خلال 24 ساعة. يمكنك الآن مراسلته مباشرة من الزر أدناه."
            )
            directive = UIDirective(
                action=UIAction.SHOW_CONFIRMATION,
                payload={
                    "message": msg,
                    "order": order,
                    "lawyer_id": lawyer.id,
                    "lawyer_profile_url": f"/api/v1/lawyers/{lawyer.id}",
                    "contact_enabled": True,
                },
                suggested_replies=["لدي قضية أخرى", "متابعة حالة الطلب"],
                input_enabled=True,
            ).model_dump(mode="json")

            return {
                "messages": [AIMessage(content=msg)],
                "selected_lawyer_id": lawyer.id,
                "pending_confirm_lawyer_id": None,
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
                suggested_replies=[f"أختار {c['name']}" for c in candidates[:3]] + ["تغيير المحامي"],
            ).model_dump(mode="json")
            return {
                "messages": [AIMessage(content=msg)],
                "pending_confirm_lawyer_id": None,
                "directive": directive,
                "stage": "selecting",
            }

    # Handle refinement of gender, budget, city, or switching to a brand new legal topic while cards are shown
    _has_gender_refine = bool(re.search(r"(?:^|\s)(?:بنت|أنثى|انثى|بنات|امرأة|امراة|محامية|محاميه|محاميات|رجل|ذكر)(?:\s|$|[،.!؟])", user_text))
    _budget_m = re.search(r"(\d{2,5})\s*(?:ريال|ر\.س|جنيه|دولار|درهم|sar|egp|usd|aed)?", user_text, re.IGNORECASE)
    _has_budget_refine = bool(_budget_m) and any(k in user_text for k in ("ميزاني", "سعر", "ريال", "جنيه", "دولار", "حد أقصى", "أقل من"))
    if _has_gender_refine or _has_budget_refine:
        if any(k in user_text for k in ("ابتزاز", "طلاق", "خلع", "فصل", "شركة", "إيجار", "ايجار", "سرقة", "تزوير", "يضربني")):
            res = await intake_node({**state, "stage": "intake", "pending_confirm_lawyer_id": None})
            if res.get("stage") == "recommending":
                return await recommend_node({**state, **res})
            return res
        updated_case = dict(case)
        if re.search(r"(?:^|\s)(?:بنت|أنثى|انثى|بنات|امرأة|امراة|محامية|محاميه|محاميات)(?:\s|$|[،.!؟])", user_text):
            updated_case["preferred_gender"] = "female"
        elif re.search(r"(?:^|\s)(?:رجل|ذكر)(?:\s|$|[،.!؟])", user_text):
            updated_case["preferred_gender"] = "male"
        if _has_budget_refine and _budget_m:
            updated_case["budget_max_hourly"] = float(_budget_m.group(1))
        return await recommend_node({**state, "case": updated_case, "widen_budget": False, "excluded_lawyer_ids": []})

    # If the user asks a general/preparation question while lawyer cards are shown, answer naturally like ChatGPT!
    msg = ""
    try:
        chatgpt_sys = build_chatgpt_legal_prompt(lawyers_repo.practice_areas())
        cand_names = "، ".join(c["name"] for c in candidates[:3])
        chat_msgs: list[BaseMessage] = [
            SystemMessage(
                content=(
                    f"{chatgpt_sys}\n\n"
                    f"[ملاحظة داخلية: تم بالفعل عرض هؤلاء المحامين للعميل: {cand_names}. "
                    "أجب على سؤال العميل الحالي بشكل مفيد وطبيعي (مثل تجهيز المستندات أو نصائح الاستشارة)، "
                    "ثم ذكّره بلطف في جملة قصيرة أنه يمكنه اختيار أحدهم من البطاقات أو الأزرار أدناه عندما يكون جاهزاً.]"
                )
            )
        ]
        for m in (state.get("messages") or [])[-10:]:
            if isinstance(m, (HumanMessage, AIMessage)):
                chat_msgs.append(m)
        ai_ans = await invoke_text(chat_msgs, temperature=0.6)
        msg = str(ai_ans.content or "").strip()
    except Exception:
        logger.debug("ChatGPT fallback in selection_node failed", exc_info=True)

    if not msg:
        count_label = "أحد المحامين المرشحين" if len(candidates) > 1 else "المحامي المرشح"
        msg = f"من فضلك اختر {count_label} من القائمة، أو اضغط «تغيير المحامي» لعرض خيارات أخرى."

    directive = UIDirective(
        action=UIAction.SHOW_CHAT,
        payload={"message": msg, "lawyers": candidates},
        suggested_replies=[f"أختار {c['name']}" for c in candidates[:3]] + ["تغيير المحامي"],
    ).model_dump(mode="json")
    return {
        "messages": [AIMessage(content=msg)],
        "pending_confirm_lawyer_id": None,
        "directive": directive,
        "stage": "selecting",
    }
