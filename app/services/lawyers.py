"""Lawyer repository. Loads profiles from data/company_docs/lawyers.json."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from app.config import settings
from app.domain.models import Lawyer

COMPANY_LAWYERS_PATH = Path(settings.data_dir) / "company_docs" / "lawyers.json"
SAMPLE_LAWYERS_PATH = Path(settings.data_dir) / "company_docs" / "lawyers_sample_30.json"


def _resolve_lawyers_path(path: Path) -> Path:
    if path.exists():
        return path
    if path == COMPANY_LAWYERS_PATH and SAMPLE_LAWYERS_PATH.exists():
        return SAMPLE_LAWYERS_PATH
    return path


_LANGUAGE_ALIASES: dict[str, str] = {
    "arabic": "arabic", "ar": "arabic", "عربي": "arabic", "العربية": "arabic", "عربية": "arabic", "العربي": "arabic",
    "english": "english", "en": "english", "انجليزي": "english", "إنجليزي": "english", "الإنجليزية": "english", "انجليزية": "english",
    "french": "french", "fr": "french", "فرنسي": "french", "الفرنسية": "french", "français": "french",
    "spanish": "spanish", "es": "spanish", "إسباني": "spanish", "اسباني": "spanish", "الإسبانية": "spanish", "español": "spanish",
    "german": "german", "de": "german", "ألماني": "german", "الماني": "german", "الألمانية": "german", "deutsch": "german",
    "turkish": "turkish", "tr": "turkish", "تركي": "turkish", "التركية": "turkish", "türkçe": "turkish",
    "italian": "italian", "it": "italian", "إيطالي": "italian", "ايطالي": "italian", "الإيطالية": "italian",
    "russian": "russian", "ru": "russian", "روسي": "russian", "الروسية": "russian",
    "urdu": "urdu", "ur": "urdu", "أردو": "urdu", "الأردية": "urdu",
    "hindi": "hindi", "hi": "hindi", "هندي": "hindi", "الهندية": "hindi",
    "chinese": "chinese", "zh": "chinese", "صيني": "chinese", "الصينية": "chinese",
    "portuguese": "portuguese", "pt": "portuguese", "برتغالي": "portuguese", "البرتغالية": "portuguese",
}
_IGNORED_RAW_FIELDS = {"email", "phone"}


def stable_lawyer_id(name: str, city: str, specialization: str) -> str:
    key = f"{name.strip()}|{city.strip()}|{specialization.strip()}"
    return "l_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def canon_lang(value: str) -> str:
    folded = value.strip().lower()
    return _LANGUAGE_ALIASES.get(folded, folded)


def _normalize(raw: dict) -> dict:
    """Map company_docs lawyer records onto the internal Lawyer schema.

    Email and phone stay in the source file and are never copied onto the model.
    """
    raw = {k: v for k, v in raw.items() if k not in _IGNORED_RAW_FIELDS}
    spec = (raw.get("specialization") or "عام").strip()
    city = (raw.get("city") or "").strip()
    region = (raw.get("region") or "").strip()
    jurisdictions = [j for j in dict.fromkeys([city, region]) if j]
    available = bool(raw.get("available"))
    active = (raw.get("account_status") or "").strip() == "نشط"
    hourly_rate = float(raw.get("hourly_rate") or 150.0)
    consult_minor = int(raw.get("consultation_fee_minor") or round(hourly_rate * 100))
    years_exp = int(raw.get("years_experience") or 0)
    langs_raw = raw.get("languages") or ["arabic"]
    langs = [canon_lang(str(x)) for x in langs_raw] or ["arabic"]
    bio_text = (raw.get("bio") or "").strip() or (
        f"متخصص في {spec}. "
        f"المدينة: {city or 'غير محددة'}، المنطقة: {region or 'غير محددة'}."
    )
    return {
        "id": stable_lawyer_id(raw.get("name") or "", city, spec),
        "name": raw["name"],
        "headline": spec,
        "bio": bio_text,
        "practice_areas": [spec],
        "jurisdictions": jurisdictions or ["غير محدد"],
        "languages": langs,
        "hourly_rate": hourly_rate,
        "consultation_fee_minor": consult_minor,
        "currency": settings.currency,
        "rating": float(raw.get("rate") or 0),
        "years_experience": years_exp,
        "accepting_clients": available and active,
        "photo_url": None,
    }


def _norm_ar(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", t)
    t = re.sub(r"[أإآ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", t)


_GENERIC_AREA_WORDS = {"القضايا", "قضايا", "النظام", "منازعات", "ومنازعات", "القانونيه", "قانونيه"}


def _token_overlap(needle: str, haystack: str) -> bool:
    n, h = _norm_ar(needle), _norm_ar(haystack)
    if not n:
        return True
    if n in h or h in n:
        return True
    # Match only meaningful normalized words (>= 3 chars), ignoring generic words like "القضايا"
    n_words = {w for w in n.split() if len(w) >= 3 and w not in _GENERIC_AREA_WORDS}
    h_words = {w for w in h.split() if w not in _GENERIC_AREA_WORDS}
    return bool(n_words & h_words)


_NON_SAUDI_KEYWORDS = (
    "مصر", "القاهرة", "الجيزة", "الإسكندرية", "الاسكندرية",
    "الإمارات", "الامارات", "دبي", "أبوظبي", "ابوظبي", "الشارقة",
)


def _is_saudi_jurisdictions(jurisdictions: list[str]) -> bool:
    joined = " ".join(jurisdictions or [])
    return not any(k in joined for k in _NON_SAUDI_KEYWORDS)


class LawyerRepository:
    def __init__(self, path: Path = COMPANY_LAWYERS_PATH):
        resolved = _resolve_lawyers_path(path)
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        rows = payload["lawyers"] if isinstance(payload, dict) else payload
        self._lawyers: dict[str, Lawyer] = {}
        self.load_records(rows)

    def load_records(self, rows: list[dict]) -> None:
        """Load or refresh Saudi-only lawyer records (from JSON or Backend API)."""
        loaded: dict[str, Lawyer] = {}
        for raw in rows:
            data = _normalize(raw)
            if not _is_saudi_jurisdictions(data.get("jurisdictions") or []):
                continue
            lawyer_id = data["id"]
            if lawyer_id in loaded:
                raise ValueError(f"Duplicate lawyer id {lawyer_id}")
            loaded[lawyer_id] = Lawyer(**data)
        self._lawyers = loaded

    def all(self) -> list[Lawyer]:
        return list(self._lawyers.values())

    def get(self, lawyer_id: str) -> Lawyer | None:
        return self._lawyers.get(lawyer_id)

    def practice_areas(self) -> list[str]:
        return sorted({a for l in self._lawyers.values() for a in l.practice_areas})

    def filter(self, practice_area=None, jurisdiction=None, max_hourly_rate=None, language=None) -> list[Lawyer]:
        out = []
        for l in self._lawyers.values():
            if not l.accepting_clients:
                continue
            if practice_area and not any(_token_overlap(practice_area, a) for a in l.practice_areas):
                continue
            if jurisdiction and not any(_token_overlap(jurisdiction, j) for j in l.jurisdictions):
                continue
            if max_hourly_rate and l.hourly_rate > max_hourly_rate:
                continue
            if language and canon_lang(language) not in [canon_lang(x) for x in l.languages]:
                continue
            out.append(l)
        return out


lawyers_repo = LawyerRepository()
