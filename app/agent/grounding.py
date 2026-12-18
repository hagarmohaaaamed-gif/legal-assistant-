"""Deterministic guards: greetings, match readiness, and ungrounded legal claims."""
from __future__ import annotations

import re

KNOWLEDGE_SCORE_MIN = 0.25
DISCLAIMER = "هذا ليس استشارة قانونية."
REFUSAL = (
    "المعلومة غير متوفرة في بيانات المنصة. "
    "صفّ مشكلتك والمدينة لأرشّح لك محامياً مناسباً."
)

_LEGAL_CLAIM_RE = re.compile(
    r"المادة|نظام|وفقاً\s*للقانون|وفقا\s*للقانون|بموجب"
)
_GREETING_RE = re.compile(
    r"^\s*(السلام\s*عليكم(\s*ورحمة\s*الله(\s*وبركاته)?)?|سلام\s*عليكم(\s*ورحمة\s*الله(\s*وبركاته)?)?|وعليكم\s*السلام(\s*ورحمة\s*الله(\s*وبركاته)?)?|مرحبا[اً]?|أهلا[اً]?|اهلا|"
    r"صباح\s*الخير|مساء\s*الخير|hi|hello|hey|good\s*(morning|evening))\s*[!.؟]?\s*$",
    re.IGNORECASE,
)
WIDEN_JURISDICTION = "توسيع الموقع"
WIDEN_BUDGET = "زيادة الميزانية"


def normalize_chat_text(text: str) -> str:
    """Collapse tatweel and repeated alef so 'االسلام' still matches a greeting."""
    t = (text or "").replace("\u0640", "")
    t = re.sub(r"ا{2,}", "ا", t)
    t = re.sub(r"أ{2,}", "أ", t)
    t = re.sub(r"إ{2,}", "إ", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def is_greeting(text: str) -> bool:
    return bool(_GREETING_RE.match(normalize_chat_text(text)))


def case_ready_for_match(case: dict, *, widen_jurisdiction: bool = False) -> bool:
    """Need a story plus practice area and a city, unless the matter is an emergency or the user widened location."""
    summary = (case.get("summary") or "").strip()
    facts = case.get("key_facts") or []
    has_story = bool(summary or facts)
    has_area = bool(case.get("practice_area"))
    has_city = bool((case.get("jurisdiction") or "").strip())
    if not has_story or not has_area:
        return False
    if has_city or widen_jurisdiction:
        return True
    return case.get("urgency") == "emergency"


def usable_excerpts(hits: list[dict], min_score: float = KNOWLEDGE_SCORE_MIN) -> list[dict]:
    return [h for h in hits if float(h.get("score") or 0) >= min_score]


def looks_like_legal_claim(text: str) -> bool:
    return bool(_LEGAL_CLAIM_RE.search(text or ""))


def with_disclaimer_once(text: str, prior_ai: list[str]) -> str:
    body = (text or "").strip()
    if body.startswith(DISCLAIMER) or any(DISCLAIMER in (p or "") for p in prior_ai):
        return body
    return f"{DISCLAIMER}\n{body}"


def apply_grounding(reply: str, *, allowed: bool, prior_ai: list[str]) -> str:
    """If the model states a legal rule without a usable excerpt, replace the reply."""
    text = (reply or "").strip()
    if not allowed and looks_like_legal_claim(text):
        return with_disclaimer_once(REFUSAL, prior_ai)
    if allowed and looks_like_legal_claim(text):
        return with_disclaimer_once(text, prior_ai)
    return text


def recommendation_prefix(case: dict, *, widen_jurisdiction: bool) -> str:
    city = (case.get("jurisdiction") or "").strip()
    if case.get("urgency") == "emergency" and not city:
        return "الترشيح على مستوى المملكة لأن المدينة غير محددة.\n"
    if widen_jurisdiction:
        return "تم توسيع نطاق البحث ليشمل مدناً أخرى.\n"
    return ""


ADVICE_REFUSAL_PREFIX = (
    "أعتذر، لا يمكنني تقديم استشارات أو آراء قانونية؛ دوري هو مساعدتك في الوصول إلى أنسب محامٍ مختص لقضيتك."
)
SCOPE_REDIRECT_PREFIX = (
    "لأتمكن من ترشيح المحامي الأنسب لك، دعنا نركز فقط على تفاصيل مشكلتك القانونية."
)


def enforce_intake_scope(reply: str, reply_mode: str) -> str:
    """Ensure the assistant never gives legal advice and stays strictly on-case."""
    text = (reply or "").strip()
    if reply_mode == "refuse_advice":
        if "لا يمكنني تقديم" not in text and "دوري" not in text:
            return f"{ADVICE_REFUSAL_PREFIX}\n{text}".strip()
        return text
    if reply_mode == "redirect_scope":
        if "نركز" not in text and "مشكلتك القانونية" not in text:
            return f"{SCOPE_REDIRECT_PREFIX}\n{text}".strip()
        return text
    if looks_like_legal_claim(text):
        return ADVICE_REFUSAL_PREFIX
    return text
