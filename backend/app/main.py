"""PinMood — FastAPI-бэкенд анализа тональности отзывов Pinduoduo.

Запуск из корня проекта:
    uvicorn backend.app.main:app --reload
Документация API: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .config import settings
from .schemas import ModelAnswer, PredictRequest, PredictResponse
from .services import batch
from .services.examples import EXAMPLES
from .services.model_service import LABELS_RU, model_service
from .services.text_utils import clean_text, is_meaningful
from .services.translator import translator

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
log = logging.getLogger("pinmood")
STARTED = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # модель и токенизатор поднимаются ОДИН раз при старте сервера
    log.info("🍓 Загрузка моделей...")
    await run_in_threadpool(model_service.load)
    log.info("🍓 Готово: основная модель = %s (%.2f c)", model_service.primary, model_service.load_seconds)
    log.info("🍓 Откройте http://127.0.0.1:8000")
    yield


app = FastAPI(
    title="PinMood API — тональность отзывов Pinduoduo",
    description="BERT (chinese) vs TF-IDF+LogReg. Анализ одного отзыва и пакетный CSV.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _answer(name: str, p) -> ModelAnswer:
    return ModelAnswer(model=name, label=p.label, label_ru=LABELS_RU[p.sentiment], sentiment=p.sentiment,
                       confidence=p.confidence, probabilities=p.probabilities, is_uncertain=p.is_uncertain)


@app.get("/health", tags=["service"])
def health():
    info = model_service.info()
    return {
        "status": "ok" if model_service.ready else "degraded",
        "model_loaded": model_service.ready,
        "tokenizer_loaded": "bert" in model_service.engines or model_service.ready,
        "translator_available": translator.available,
        "translator_last_error": translator.last_error,
        "uptime_s": round(time.time() - STARTED, 1),
        **info,
    }


@app.get("/api/examples", tags=["service"])
def examples():
    return EXAMPLES


@app.post("/api/predict", response_model=PredictResponse, tags=["predict"])
def predict(req: PredictRequest):
    if not model_service.ready:
        raise HTTPException(503, "Модель не загружена")
    text = req.text.strip()
    cleaned = clean_text(text)
    if not is_meaningful(cleaned):
        raise HTTPException(422, "Введите осмысленный текст отзыва (хотя бы пару иероглифов)")
    engine = req.model or model_service.primary
    if engine not in model_service.engines:
        raise HTTPException(400, f"Модель '{engine}' не загружена. Доступны: {list(model_service.engines)}")

    t0 = time.perf_counter()
    main = _answer(engine, model_service.predict_texts([cleaned], engine)[0])
    compare = None
    if req.compare:
        other = "baseline" if engine == "bert" else "bert"
        if other in model_service.engines:
            compare = _answer(other, model_service.predict_texts([cleaned], other)[0])
    latency = (time.perf_counter() - t0) * 1000
    tr = translator.translate(text) if req.translate else None
    return PredictResponse(**main.model_dump(), text=text, clean_text=cleaned, translation=tr,
                           compare=compare, latency_ms=round(latency, 1))


@app.post("/api/predict-batch", tags=["predict"])
async def predict_batch(
    file: UploadFile = File(..., description=".csv с отзывами"),
    text_column: Optional[str] = Form(None, description="колонка с текстом (если пусто — определится сама)"),
    translate: bool = Form(True),
    top_n: int = Form(10, ge=1, le=50),
):
    if not model_service.ready:
        raise HTTPException(503, "Модель не загружена")
    if not (file.filename or "").lower().endswith((".csv", ".txt")):
        raise HTTPException(400, "Нужен файл .csv")
    raw = await file.read()
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"Файл больше {settings.max_upload_mb} МБ")
    t0 = time.perf_counter()
    try:
        res = await run_in_threadpool(batch.analyze, raw, text_column or None, translate, top_n)
    except batch.BatchError as e:
        raise HTTPException(400, str(e))
    res["summary"]["filename"] = file.filename
    res["summary"]["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    res["download"] = {"csv": f"/api/download/{res['job_id']}?format=csv",
                       "json": f"/api/download/{res['job_id']}?format=json"}
    return res


@app.get("/api/download/{job_id}", tags=["predict"])
def download(job_id: str, format: str = Query("csv", pattern="^(csv|json)$")):
    try:
        data, mime, name = batch.export(job_id, format)
    except batch.BatchError as e:
        raise HTTPException(404, str(e))
    return Response(data, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/model-info", tags=["service"])
def model_info():
    path = settings.reports_dir / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    images = sorted(p.name for p in settings.reports_dir.glob("*.png")) if settings.reports_dir.exists() else []
    return {"runtime": model_service.info(), "metrics": metrics, "images": images}


@app.get("/api/sample-csv", tags=["service"])
def sample_csv():
    p = settings.root / "data" / "examples" / "pinduoduo_sample_reviews.csv"
    if not p.exists():
        raise HTTPException(404, "Пример не найден")
    return FileResponse(p, media_type="text/csv", filename=p.name)


settings.reports_dir.mkdir(exist_ok=True)
app.mount("/reports", StaticFiles(directory=settings.reports_dir), name="reports")
# фронтенд монтируется последним, чтобы не перекрывать /api
app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
