"""Загрузка моделей и инференс.

Порядок выбора движка (MODEL_ENGINE=auto):
  1) BERT из saved_model/ (если папка есть и установлен torch + transformers);
  2) бейзлайн TF-IDF + LogReg из models/baseline/tfidf_lr.joblib;
  3) если joblib отсутствует/несовместим — бейзлайн обучается на демо-данных за пару секунд.
Обе модели загружаются один раз при старте сервера (lifespan).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import settings
from .text_utils import clean_text

log = logging.getLogger("pinmood.model")

LABELS = ["negative", "positive"]
LABELS_RU = {"negative": "Негатив", "positive": "Позитив", "neutral": "Спорный"}


class BertEngine:
    name = "bert"

    def __init__(self, path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(self.device).eval()
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        # приводим порядок выходов к [negative, positive]
        if set(id2label.values()) >= set(LABELS):
            self.order = [next(i for i, l in id2label.items() if l == lab) for lab in LABELS]
        else:  # LABEL_0 / LABEL_1 -> считаем 0=negative, 1=positive (как в датасете)
            self.order = [0, 1]
        cp = getattr(self.model.config, "_name_or_path", "") or str(path)
        self.description = f"BERT fine-tuned ({self.model.config.model_type}, {self.device})"
        self.checkpoint = cp

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        out = []
        bs = settings.batch_size
        with self.torch.inference_mode():
            for i in range(0, len(texts), bs):
                enc = self.tokenizer(texts[i:i + bs], truncation=True, max_length=settings.max_len,
                                     padding=True, return_tensors="pt").to(self.device)
                p = self.torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
                out.append(p[:, self.order])
        return np.concatenate(out) if out else np.zeros((0, 2))


class BaselineEngine:
    name = "baseline"
    description = "TF-IDF (char_wb 1–3) + LogisticRegression"

    def __init__(self, pipeline, source: str):
        self.pipeline = pipeline
        self.source = source
        classes = list(pipeline.classes_)
        self.order = [classes.index(0), classes.index(1)]

    @classmethod
    def load(cls):
        import joblib
        path = settings.baseline_path
        if path.exists():
            try:
                obj = joblib.load(path)
                pipe = obj["pipeline"] if isinstance(obj, dict) else obj
                pipe.predict_proba(["测试"])
                return cls(pipe, f"файл {path.name}")
            except Exception as e:  # несовместимая версия sklearn и т.п.
                log.warning("Не удалось загрузить бейзлайн (%s) — обучаю заново на демо-данных", e)
        return cls(cls._train_on_demo(), "обучен при старте на демо-данных")

    @staticmethod
    def _train_on_demo():
        import pandas as pd
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        if not settings.demo_data.exists():
            import sys
            sys.path.insert(0, str(settings.root))
            from ml.make_demo_dataset import build
            settings.demo_data.parent.mkdir(parents=True, exist_ok=True)
            build().to_csv(settings.demo_data, index=False, encoding="utf-8-sig")
        df = pd.read_csv(settings.demo_data, encoding="utf-8-sig")
        df["text"] = df["review"].map(clean_text)
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced")),
        ]).fit(df["text"], df["label"])
        try:
            import joblib
            settings.baseline_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"pipeline": pipe, "labels": LABELS}, settings.baseline_path)
        except Exception:
            pass
        return pipe

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 2))
        return self.pipeline.predict_proba(texts)[:, self.order]


@dataclass
class Prediction:
    label: str
    sentiment: str           # positive / negative / neutral(спорный)
    confidence: float
    probabilities: dict
    is_uncertain: bool


@dataclass
class ModelService:
    engines: dict = field(default_factory=dict)
    primary: str | None = None
    errors: dict = field(default_factory=dict)
    load_seconds: float = 0.0

    def load(self):
        t0 = time.time()
        want = settings.model_engine
        if want in ("auto", "bert"):
            if (settings.bert_dir / "config.json").exists():
                try:
                    self.engines["bert"] = BertEngine(settings.bert_dir)
                    log.info("✅ BERT загружен из %s", settings.bert_dir)
                except ImportError as e:
                    self.errors["bert"] = f"не установлен torch/transformers: {e}"
                except Exception as e:
                    self.errors["bert"] = f"ошибка загрузки: {e}"
            else:
                self.errors["bert"] = "saved_model/ пуст — обучите модель в Colab (см. README)"
            if "bert" in self.errors:
                log.warning("BERT недоступен: %s", self.errors["bert"])
        try:
            self.engines["baseline"] = BaselineEngine.load()
            log.info("✅ Baseline: %s", self.engines["baseline"].source)
        except Exception as e:
            self.errors["baseline"] = str(e)
            log.exception("Baseline не загружен")
        self.primary = "bert" if "bert" in self.engines and want != "baseline" else (
            "baseline" if "baseline" in self.engines else None)
        self.load_seconds = round(time.time() - t0, 2)

    @property
    def ready(self) -> bool:
        return self.primary is not None

    def engine(self, name: str | None = None):
        name = name or self.primary
        if name not in self.engines:
            raise KeyError(f"Модель '{name}' не загружена")
        return self.engines[name]

    def predict_texts(self, texts: list[str], engine: str | None = None) -> list[Prediction]:
        cleaned = [clean_text(t) or str(t) for t in texts]
        proba = self.engine(engine).predict_proba(cleaned)
        res = []
        for p in proba:
            idx = int(np.argmax(p))
            conf = float(p[idx])
            unc = conf < settings.uncertain_threshold
            res.append(Prediction(
                label=LABELS[idx],
                sentiment="neutral" if unc else LABELS[idx],
                confidence=round(conf, 4),
                probabilities={"negative": round(float(p[0]), 4), "positive": round(float(p[1]), 4)},
                is_uncertain=unc,
            ))
        return res

    def info(self) -> dict:
        return {
            "primary": self.primary,
            "loaded": {k: getattr(v, "description", k) for k, v in self.engines.items()},
            "bert_checkpoint": getattr(self.engines.get("bert"), "checkpoint", None),
            "baseline_source": getattr(self.engines.get("baseline"), "source", None),
            "errors": self.errors,
            "classes": LABELS,
            "uncertain_threshold": settings.uncertain_threshold,
            "load_seconds": self.load_seconds,
        }


model_service = ModelService()
