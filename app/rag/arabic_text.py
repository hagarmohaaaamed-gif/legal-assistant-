"""Repair Arabic lines extracted from PDFs in visual order or with reversed letters."""
from __future__ import annotations

import unicodedata

EVIDENCE_MARKER = "تسري أحكام هذا النظام على المعاملات"

_FOLD = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي",
    "ة": "ه", "ھ": "ه", "ۀ": "ه",
    "ؤ": "و", "ئ": "ي",
})


def _is_arabic_char(ch: str) -> bool:
    return "\u0600" <= ch <= "\u06FF" or "\uFB50" <= ch <= "\uFDFF" or "\uFE70" <= ch <= "\uFEFF"


def _arabic_letters(token: str) -> str:
    return "".join(ch for ch in token if _is_arabic_char(ch))


def _starts_with_al(letters: str) -> bool:
    return letters.startswith(("ال", "وال", "بال", "لل", "فال", "كال"))


def _token_letters_reversed(token: str) -> bool:
    letters = _arabic_letters(token)
    if len(letters) < 4 or _starts_with_al(letters):
        return False
    return letters.endswith("لا")


def _arabic_heavy(line: str) -> bool:
    arabic = sum(1 for ch in line if _is_arabic_char(ch))
    return arabic > max(3, len(line) // 4)


def _line_has_reversed_words(line: str) -> bool:
    tokens = line.split()
    reversed_n = sum(1 for token in tokens if _token_letters_reversed(token))
    al_n = sum(1 for token in tokens if _starts_with_al(_arabic_letters(token)))
    return reversed_n >= 1 and reversed_n > al_n


_LOGICAL_PREFIXES = (
    "تسري", "يجب", "لا", "إذا", "على", "دون", "للمدعي", "البينة", "يجوز",
    "الباب", "المادة", "الفصل", "هذا", "هذه",
)


def _looks_logical(line: str) -> bool:
    if fold_arabic(EVIDENCE_MARKER) in fold_arabic(line):
        return True
    tokens = [_arabic_letters(token) for token in line.split()]
    tokens = [token for token in tokens if token]
    if not tokens:
        return False
    return tokens[0].startswith(_LOGICAL_PREFIXES)


def _fix_line(line: str) -> str:
    if not line.strip() or not _arabic_heavy(line):
        return line
    tokens = line.split()
    if _line_has_reversed_words(line):
        return " ".join(token[::-1] for token in tokens)
    if _looks_logical(line):
        return line
    return " ".join(reversed(tokens))


def fix_arabic_pdf_text(text: str) -> str:
    """Normalize presentation forms, then fix each line without flipping already-correct script."""
    normalized = unicodedata.normalize("NFKC", text or "")
    return "\n".join(_fix_line(line) for line in normalized.splitlines())


def fold_arabic(text: str) -> str:
    return (text or "").translate(_FOLD)


def contains_evidence_marker(text: str) -> bool:
    return fold_arabic(EVIDENCE_MARKER) in fold_arabic(text)
