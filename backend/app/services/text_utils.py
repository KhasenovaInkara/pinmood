"""Очистка китайских отзывов.

Одна и та же функция используется и при обучении (ml/), и при инференсе (backend/),
чтобы модель видела текст в одинаковом виде.
"""
from __future__ import annotations

import html
import re
import unicodedata

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_HTML_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
# оставляем китайские иероглифы, латиницу, цифры и обычную пунктуацию (CJK + ASCII)
_ALLOWED_RE = re.compile(
    r"[^一-鿿㐀-䶿A-Za-z0-9"
    r"，。！？、；：“”‘’（）《》【】…—～·,.!?;:'\"()\[\]%+\-/ ]"
)
# схлопываем повторы пунктуации: "！！！！！" -> "！！！"
_REPEAT_PUNCT_RE = re.compile(r"([，。！？!?.,~～…])\1{3,}")


def clean_text(text: object) -> str:
    """Нормализует отзыв: HTML, ссылки, эмодзи/мусорные символы, лишние пробелы."""
    if text is None:
        return ""
    s = str(text)
    if s.lower() in {"nan", "none", "null"}:
        return ""
    s = html.unescape(s)
    s = unicodedata.normalize("NFKC", s)  # полноширинные латиница/цифры -> обычные
    # NFKC превращает китайскую пунктуацию в ASCII (，-> ,) — это нормально и единообразно
    s = _HTML_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = _ALLOWED_RE.sub(" ", s)
    s = _REPEAT_PUNCT_RE.sub(r"\1\1\1", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def is_meaningful(text: str, min_len: int = 2) -> bool:
    """Отзыв пригоден для анализа, если в нём есть хотя бы min_len букв/иероглифов."""
    letters = re.findall(r"[一-鿿㐀-䶿A-Za-z]", text or "")
    return len(letters) >= min_len
