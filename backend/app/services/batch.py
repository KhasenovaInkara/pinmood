"""Пакетный анализ CSV: чтение, авто-поиск колонки, предсказание, сводка, красные флаги, экспорт."""
from __future__ import annotations

import io
import json
import uuid
from collections import OrderedDict

import numpy as np
import pandas as pd

from ..config import settings
from .model_service import model_service
from .text_utils import clean_text, is_meaningful
from .translator import translator

TEXT_COLUMN_HINTS = ["review", "reviews", "text", "comment", "comments", "content", "body",
                     "评论", "评价", "内容", "评论内容", "отзыв", "текст"]

_JOBS: "OrderedDict[str, pd.DataFrame]" = OrderedDict()
_MAX_JOBS = 20


class BatchError(ValueError):
    pass


def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    last = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "cp1251"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python",
                             dtype=str, keep_default_na=False, on_bad_lines="skip")
            if df.shape[1] >= 1:
                df.columns = [str(c).strip() for c in df.columns]
                return df
        except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            last = e
    raise BatchError(f"Не удалось прочитать CSV ({last}). Сохраните файл в UTF-8.")


def detect_text_column(df: pd.DataFrame) -> str:
    lower = {c.lower(): c for c in df.columns}
    for h in TEXT_COLUMN_HINTS:
        if h in lower:
            return lower[h]
    # иначе — колонка с максимальной долей иероглифов
    best, score = df.columns[0], -1.0
    for c in df.columns:
        s = df[c].astype(str).head(200)
        sc = s.str.count(r"[一-鿿]").mean()
        if sc > score:
            best, score = c, sc
    return best


def analyze(raw: bytes, text_column: str | None, translate: bool, top_n: int) -> dict:
    df = read_csv_bytes(raw)
    if df.empty:
        raise BatchError("CSV пустой")
    col = text_column if text_column else detect_text_column(df)
    if col not in df.columns:
        raise BatchError(f"Колонка «{col}» не найдена. Доступны: {', '.join(df.columns)}")
    if len(df) > settings.max_csv_rows:
        raise BatchError(f"Слишком много строк ({len(df)}). Лимит: {settings.max_csv_rows}")

    df = df.copy()
    df.insert(0, "row", np.arange(1, len(df) + 1))
    df["_clean"] = df[col].map(clean_text)
    mask = df["_clean"].map(is_meaningful)
    work = df[mask].copy()
    skipped = int((~mask).sum())
    if work.empty:
        raise BatchError(f"В колонке «{col}» нет текстов для анализа")

    preds = model_service.predict_texts(work["_clean"].tolist())
    work["sentiment"] = [p.sentiment for p in preds]
    work["label"] = [p.label for p in preds]
    work["confidence"] = [p.confidence for p in preds]
    work["p_negative"] = [p.probabilities["negative"] for p in preds]
    work["p_positive"] = [p.probabilities["positive"] for p in preds]

    n = len(work)
    cnt = work["sentiment"].value_counts().to_dict()
    pos, neg, neu = cnt.get("positive", 0), cnt.get("negative", 0), cnt.get("neutral", 0)
    satisfaction = float(work["p_positive"].mean() * 100)
    hist, edges = np.histogram(work["p_negative"], bins=10, range=(0, 1))

    summary = {
        "total_rows": int(len(df)), "analyzed": n, "skipped_empty": skipped,
        "text_column": col, "columns": list(df.columns.drop(["row", "_clean"])),
        "positive": int(pos), "negative": int(neg), "neutral": int(neu),
        "positive_share": round(pos / n * 100, 1), "negative_share": round(neg / n * 100, 1),
        "neutral_share": round(neu / n * 100, 1),
        "satisfaction_index": round(satisfaction, 1),
        "avg_confidence": round(float(work["confidence"].mean() * 100), 1),
        "neg_prob_histogram": {"counts": hist.tolist(),
                               "bins": [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(hist))]},
        "model": model_service.primary,
    }

    flags = work[work["label"] == "negative"].sort_values("p_negative", ascending=False).head(top_n)
    tr = translator.translate_many(flags[col].astype(str).tolist()) if translate else [None] * len(flags)
    red_flags = [{
        "row": int(r["row"]), "text": str(df.loc[i, col]),
        "p_negative": float(r["p_negative"]), "confidence": float(r["confidence"]),
        "translation": t,
    } for (i, r), t in zip(flags.iterrows(), tr)]

    # выгрузка: исходные колонки + результаты
    out = df.drop(columns=["_clean"]).merge(
        work[["row", "sentiment", "label", "confidence", "p_negative", "p_positive"]], on="row", how="left")
    out["sentiment"] = out["sentiment"].fillna("skipped")
    tr_map = {f["row"]: (f["translation"] or {}).get("text") for f in red_flags}
    out["translation_ru"] = out["row"].map(tr_map)
    job_id = uuid.uuid4().hex[:12]
    _JOBS[job_id] = out
    while len(_JOBS) > _MAX_JOBS:
        _JOBS.popitem(last=False)

    records = [{
        "row": int(r["row"]), "text": str(r[col]), "sentiment": r["sentiment"],
        "confidence": None if pd.isna(r["confidence"]) else float(r["confidence"]),
        "p_negative": None if pd.isna(r["p_negative"]) else float(r["p_negative"]),
        "translation": r["translation_ru"] if isinstance(r["translation_ru"], str) else None,
    } for _, r in out.iterrows()]

    return {"job_id": job_id, "summary": summary, "red_flags": red_flags, "records": records}


def export(job_id: str, fmt: str) -> tuple[bytes, str, str]:
    if job_id not in _JOBS:
        raise BatchError("Результат не найден (сервер перезапускался?). Запустите анализ заново.")
    df = _JOBS[job_id]
    if fmt == "json":
        data = json.loads(df.to_json(orient="records", force_ascii=False))
        return (json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
                "application/json", f"pinmood_{job_id}.json")
    return df.to_csv(index=False).encode("utf-8-sig"), "text/csv", f"pinmood_{job_id}.csv"
