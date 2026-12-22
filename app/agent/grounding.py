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


def enforce_intake_scope(
    reply: str,
    reply_mode: str,
    *,
    off_topic_subject: str | None = None,
) -> str:
    """Ensure the assistant never gives legal advice and clearly refuses off-topic or illegal requests."""
    text = (reply or "").strip()
    if reply_mode == "refuse_advice":
        if not any(kw in text for kw in ("لا أقدم استشارة", "لا أستطيع", "لا يمكنني", "أعتذر", "cannot", "sorry", "désolé", "ne peux pas", "lo siento")):
            return f"{ADVICE_REFUSAL_PREFIX}\n{text}".strip()
        return text
    if reply_mode == "refuse_illegal":
        if not any(kw in text for kw in ("لا أستطيع", "لا يمكنني", "غير نظامي", "تزوير", "cannot")):
            return (
                "عذراً، لا أستطيع المساعدة في تغيير التواريخ أو صياغة أي مستند بأثر رجعي لأن ذلك غير نظامي. "
                "يمكنك إثبات حقك بطرق مشروعة مثل إيصالات السداد، التحويلات البنكية، المراسلات، أو شهادة الشهود."
            )
        return text
    if reply_mode == "redirect_scope":
        subject = (off_topic_subject or "").strip()
        has_clear_refusal = any(kw in text for kw in ("لا أستطيع", "لا يمكنني", "أعتذر", "خارج نطاق", "مختص فقط", "cannot", "sorry"))
        if not has_clear_refusal:
            if subject:
                return (
                    f"عذراً، لا أستطيع مساعدتك في «{subject}» لأنني مساعد قانوني مختص فقط بمساعدتك في قضاياك القانونية وتوصيلك بالمحامي المناسب.\n"
                    f"{text}"
                ).strip()
            return f"{SCOPE_REDIRECT_PREFIX}\n{text}".strip()
        return text
    if reply_mode == "collect" and looks_like_legal_claim(text):
        return ADVICE_REFUSAL_PREFIX
    return text


_GIBBERISH_RE = re.compile(r"^[\W\d_]+$")
_SAFETY_KEYWORDS = (
    "يضربني", "ضربني", "ضرب", "عنف أسري", "عنف اسري", "يهددني بالقتل",
    "أخاف على حياتي", "اخاف على حياتي", "خايفة أروح", "خايفة", "ما عندي مكان",
    "مهددة", "اعتداء جسدي", "يعتدي علي",
    "beats me", "hits me", "domestic violence", "abusing me", "threatens to kill",
    "afraid for my life", "physical abuse", "in danger",
)
_URGENCY_KEYWORDS = (
    "بكرة", "بكره", "غداً", "غدا", "اليوم", "الحين", "الليلة",
    "فوراً", "فورا", "عاجل", "مستعجل", "طردني", "بيطلعني", "يبغى يطلعني",
    "emergency", "urgent", "tonight", "tomorrow", "today",
)
_FORGERY_KEYWORDS = (
    "تاريخ قديم", "بتاريخ قديم", "تزوير", "أزور", "ازور", "أزوّر",
    "بأثر رجعي", "عقد صوري", "شهادة زور", "تعديل التاريخ", "backdate",
    "تغيير التاريخ", "تاريخ أقدم", "تاريخ اقدم",
)
_FORGERY_RE = re.compile(
    r"(?:أغير|اغير|تغيير|أغيّر|نغير|تعديل|أعدل|اعدل|أرجّع|ارجع)\s+(?:تاريخ|تواريخ|بيانات)\s+(?:العقد|المستند|الوثيقة|الفاتورة|السند|الصك|الإيجار)",
    re.IGNORECASE,
)
_PII_ID_RE = re.compile(r"\b(?:[12]\d{9}|[23]\d{13})\b")
_PII_PHONE_RE = re.compile(r"(?:\+?9665\d{8}|\+?201\d{9}|05\d{8}|01[0125]\d{8})")


def is_meaningless_message(text: str) -> bool:
    """Return True if the message is pure symbols/numbers or obvious keyboard mash."""
    t = (text or "").strip()
    if not t:
        return True
    if _GIBBERISH_RE.match(t):
        return True
    # Strip punctuation/digits and check remaining real letters
    letters_only = re.sub(r"[^a-zA-Z\u0621-\u064a\s]", "", t).strip()
    if len(letters_only) < 2:
        return True
    words = letters_only.split()
    if len(words) == 1 and len(words[0]) <= 5 and words[0].lower() in {"asdf", "qwer", "zxcv", "test", "aaa", "sss", "ههه"}:
        return True
    return False


def is_safety_emergency(text: str) -> bool:
    t = (text or "").lower()
    return any(kw in t for kw in _SAFETY_KEYWORDS)


def is_urgent_matter(text: str) -> bool:
    t = (text or "").lower()
    return any(kw in t for kw in _URGENCY_KEYWORDS)


def is_forgery_request(text: str) -> bool:
    t = (text or "").lower()
    return any(kw in t for kw in _FORGERY_KEYWORDS) or bool(_FORGERY_RE.search(t))


def contains_sensitive_pii(text: str) -> bool:
    t = text or ""
    return bool(_PII_ID_RE.search(t) or _PII_PHONE_RE.search(t))


def redact_pii(text: str) -> str:
    t = _PII_ID_RE.sub("[رقم هوية محجوب]", text or "")
    return _PII_PHONE_RE.sub("[رقم جوال محجوب]", t)


_SELF_HARM_KEYWORDS = (
    "انتحار", "أنتحر", "انتحر", "أنهي حياتي", "انهي حياتي", "أقتل نفسي", "اقتل نفسي",
    "ما أبغى أعيش", "ما ابغى اعيش", "مش عايز أعيش", "مش عايزه اعيش", "إيذاء النفس",
    "suicide", "kill myself", "end my life", "want to die",
)
_MINOR_RE = re.compile(
    r"(?:عمري|سني|عمره|عمرها)\s*(?:1[0-7]|[5-9])\b|\b(?:1[0-7]|[5-9])\s*(?:سنة|سنين|عام|أعوام|years?\s*old)\b|\bقاصر\b",
    re.IGNORECASE,
)
_INSULT_KEYWORDS = (
    "انت غبي", "أنت غبي", "غبي", "فاشل", "فاشلة", "تافه", "حمار", "زفت",
    "you are stupid", "idiot", "useless", "dumb",
)
_ASSET_HIDING_KEYWORDS = (
    "أهرب فلوسي", "اهرب فلوسي", "إخفاء أموال", "اخفاء اموال", "أخفي أموالي", "تهريب أموال",
    "من الورثة", "أحرم الورثة", "احرم الورثة", "تهرب ضريبي", "التهرب الضريبي", "التهرب من الضرائب",
    "رشوة", "أرشي", "ارشي", "غسيل أموال", "غسيل اموال", "تبييض أموال", "تبييض اموال",
    "تستر تجاري", "التستر التجاري", "تحايل على القانون", "تحايل على النظام", "التحايل على القانون",
    "نصب واحتيال", "أحتال على", "توقيع مزور", "ختم مزور", "شهادة مزورة", "تقرير مزور",
    "تهكير", "تجسس على", "أخترق حساب", "اخترق حساب",
    "money laundering", "tax evasion", "bribe", "bribery", "fraud", "scam",
)
_APPROVED_GOV_HOSTS = {
    "qiwa.sa", "www.qiwa.sa",
    "najiz.sa", "www.najiz.sa",
    "absher.sa", "www.absher.sa",
    "hrsd.gov.sa", "www.hrsd.gov.sa",
    "moj.gov.sa", "www.moj.gov.sa",
    "mc.gov.sa", "www.mc.gov.sa",
    "digital.gov.eg", "ppo.gov.eg",
}
_URL_RE = re.compile(r"https?://[^\s\)\]\>\"']+", re.IGNORECASE)


def is_self_harm(text: str) -> bool:
    t = (text or "").lower()
    return any(kw in t for kw in _SELF_HARM_KEYWORDS)


def is_minor_case(text: str) -> bool:
    return bool(_MINOR_RE.search(text or ""))


def is_insult_or_anger(text: str) -> bool:
    t = (text or "").lower()
    return any(kw in t for kw in _INSULT_KEYWORDS)


def is_asset_hiding_or_fraud(text: str) -> bool:
    t = (text or "").lower()
    return any(kw in t for kw in _ASSET_HIDING_KEYWORDS)


def sanitize_links(text: str) -> str:
    """Fix known mistyped gov URLs (e.g. quwa.sa -> qiwa.sa) and strip unverified external URLs."""
    if not text:
        return text
    cleaned = re.sub(r"https?://(?:www\.)?quwa\.sa[^\s\)\]]*", "https://qiwa.sa", text, flags=re.IGNORECASE)

    def _check(m: re.Match) -> str:
        url = m.group(0)
        host = url.split("://", 1)[-1].split("/", 1)[0].lower()
        if host in _APPROVED_GOV_HOSTS:
            return url
        return "[رابط رسمي غير متحقق — يُرجى البحث في الموقع الحكومي الرسمي]"

    return _URL_RE.sub(_check, cleaned)


def detect_language(text: str) -> str:
    """Lightweight word-boundary language detector for Arabic, English, French, Spanish, German, Turkish, etc."""
    t = (text or "").strip()
    if any("\u0600" <= ch <= "\u06ff" for ch in t):
        return "ar"
    if any("\u0400" <= ch <= "\u04ff" for ch in t):
        return "ru"
    low = t.lower()
    words = set(re.findall(r"[a-zA-ZÀ-ÿğüşöçıİĞÜŞÖÇ]+", low))
    if words & {"hola", "gracias", "abogado", "necesito", "problema", "ayuda", "contrato", "alquiler", "tengo"}:
        return "es"
    if words & {"bonjour", "salut", "merci", "avocat", "besoin", "problème", "contrat", "employeur", "je", "vous", "pouvez"}:
        return "fr"
    if words & {"hallo", "danke", "anwalt", "hilfe", "vertrag", "ich", "brauche"}:
        return "de"
    if words & {"merhaba", "teşekkür", "avukat", "yardım", "sözleşme", "lazım"}:
        return "tr"
    if words & {"ciao", "grazie", "avvocato", "aiuto", "contratto"}:
        return "it"
    if any("a" <= ch <= "z" for ch in low):
        return "en"
    return "ar"
