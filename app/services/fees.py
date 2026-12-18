"""Deterministic fee calculation in minor currency units. Never delegated to an LLM."""
from __future__ import annotations

from app.config import settings
from app.domain.models import Lawyer, ServiceType


_SERVICE_MULTIPLIERS: dict[str, float] = {
    ServiceType.CONSULTATION.value: 1.0,
    "initial_consultation": 1.0,
    ServiceType.CONTRACT_REVIEW.value: 1.5,
    ServiceType.DOCUMENT_DRAFTING.value: 2.0,
    ServiceType.LEGAL_REPRESENTATION.value: 3.0,
    ServiceType.COMPANY_FORMATION.value: 2.5,
    ServiceType.OTHER.value: 1.0,
}

# Deterministic conversion factors from SAR base rates to major regional & global currencies
_SAR_TO_CURRENCY: dict[str, float] = {
    "sar": 1.0,
    "aed": 0.98,
    "qar": 0.97,
    "kwd": 0.082,
    "bhd": 0.10,
    "omr": 0.103,
    "egp": 13.0,
    "jod": 0.189,
    "lbp": 23800.0,
    "iqd": 349.0,
    "mad": 2.65,
    "dzd": 35.8,
    "tnd": 0.83,
    "usd": 0.267,
    "eur": 0.248,
    "gbp": 0.211,
    "cad": 0.37,
    "aud": 0.41,
    "chf": 0.236,
    "try": 9.2,
    "jpy": 41.0,
    "cny": 1.93,
    "inr": 22.5,
    "pkr": 74.0,
    "myr": 1.18,
    "sgd": 0.36,
}

_CURRENCY_ALIASES: dict[str, str] = {
    "جنيه": "egp", "جنيه مصري": "egp", "egp": "egp", "le": "egp", "ج.م": "egp",
    "ريال": "sar", "ريال سعودي": "sar", "سعودي": "sar", "sar": "sar", "ر.س": "sar",
    "درهم": "aed", "درهم إماراتي": "aed", "درهم اماراتي": "aed", "aed": "aed",
    "دولار": "usd", "دولار أمريكي": "usd", "usd": "usd", "$": "usd",
    "يورو": "eur", "eur": "eur", "€": "eur",
    "جنيه استرليني": "gbp", "استرليني": "gbp", "gbp": "gbp", "£": "gbp",
    "دينار كويتي": "kwd", "كويتي": "kwd", "kwd": "kwd",
    "ريال قطري": "qar", "قطري": "qar", "qar": "qar",
    "دينار بحريني": "bhd", "بحريني": "bhd", "bhd": "bhd",
    "ريال عماني": "omr", "عماني": "omr", "omr": "omr",
    "دينار أردني": "jod", "أردني": "jod", "jod": "jod",
    "درهم مغربي": "mad", "مغربي": "mad", "mad": "mad",
    "دينار جزائري": "dzd", "dzd": "dzd",
    "دينار تونسي": "tnd", "tnd": "tnd",
    "ليرة تركية": "try", "تركي": "try", "try": "try",
    "ليرة لبنانية": "lbp", "lbp": "lbp",
    "دينار عراقي": "iqd", "iqd": "iqd",
    "دولار كندي": "cad", "cad": "cad",
    "دولار أسترالي": "aud", "aud": "aud",
    "فرنك سويسري": "chf", "chf": "chf",
    "ين ياباني": "jpy", "jpy": "jpy",
    "يوان صيني": "cny", "cny": "cny",
    "روبية هندية": "inr", "inr": "inr",
}


def normalize_currency(value: str | None) -> str:
    raw = (value or "").strip().lower()
    if raw in _SAR_TO_CURRENCY:
        return raw
    return _CURRENCY_ALIASES.get(raw, (settings.currency or "sar").lower())


def to_sar(amount: float, currency: str | None) -> float:
    """Convert a client budget in any supported currency back to SAR for catalog filtering."""
    curr = normalize_currency(currency)
    factor = _SAR_TO_CURRENCY.get(curr, 1.0)
    return float(amount) / factor if factor > 0 else float(amount)


def calculate(
    lawyer: Lawyer,
    service: str = "consultation",
    hours: float = 1.0,
    currency: str | None = None,
) -> dict:
    """Compute exact fee breakdown in integer minor units in the client's chosen currency."""
    target_curr = normalize_currency(currency or lawyer.currency or settings.currency)
    factor = _SAR_TO_CURRENCY.get(target_curr, 1.0)
    safe_hours = max(0.5, float(hours or 1.0))

    if service in ("initial_consultation", ServiceType.CONSULTATION.value) and lawyer.consultation_fee_minor:
        base_sar_minor = int(lawyer.consultation_fee_minor * safe_hours)
    else:
        multiplier = _SERVICE_MULTIPLIERS.get(service, 1.0)
        base_sar_minor = int(round(lawyer.hourly_rate * 100 * safe_hours * multiplier))

    base_minor = int(round(base_sar_minor * factor))
    platform_fee_minor = int(round(base_minor * settings.platform_fee_pct))
    tax_minor = int(round((base_minor + platform_fee_minor) * settings.tax_rate))
    total_minor = base_minor + platform_fee_minor + tax_minor

    return {
        "currency": target_curr,
        "service": service,
        "hours": safe_hours,
        "base_minor": base_minor,
        "platform_fee_minor": platform_fee_minor,
        "tax_minor": tax_minor,
        "total_minor": total_minor,
        "lines": [
            {"label": "أتعاب المحامي", "amount_minor": base_minor},
            {"label": "رسوم المنصة", "amount_minor": platform_fee_minor},
            {"label": "الضريبة", "amount_minor": tax_minor},
        ],
    }
