"""Бейзлайн: TF-IDF (символьные n-граммы char_wb) + LogisticRegression.

Запуск (из корня проекта):
    python ml/train_baseline.py                     # реальный датасет, если лежит в data/raw/, иначе демо
    python ml/train_baseline.py --data path/to.csv

Результат:
    models/baseline/tfidf_lr.joblib     — модель для бэкенда
    reports/metrics.json (раздел baseline), reports/baseline_confusion.png
    data/processed/{train,val,test}.csv — сплит (тот же сплит использует BERT)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.common import (DEMO_DATA, LABELS, PROCESSED, REPORTS, ROOT, compute_metrics,  # noqa: E402
                       default_data_path, load_and_preprocess, load_metrics, pick_examples,
                       plot_comparison, plot_confusion, save_metrics, split)

MODEL_PATH = ROOT / "models" / "baseline" / "tfidf_lr.joblib"


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2,
                                  sublinear_tf=True, max_features=300_000)),
        ("clf", LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced")),
    ])


def main(data_path: Path | None = None, quiet: bool = False) -> dict:
    data_path = Path(data_path) if data_path else default_data_path()
    log = (lambda *a: None) if quiet else print
    log(f"📂 Датасет: {data_path}")
    df, stats = load_and_preprocess(data_path)
    train, val, test = split(df)
    log(f"   после очистки: {len(df)} | train={len(train)} val={len(val)} test={len(test)}")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(PROCESSED / f"{name}.csv", index=False, encoding="utf-8-sig")

    t0 = time.time()
    pipe = build_pipeline().fit(train["text"], train["label"])
    log(f"⏱  обучение: {time.time() - t0:.1f} c")

    proba = pipe.predict_proba(test["text"])
    pred = proba.argmax(1)
    m = compute_metrics(test["label"], pred)
    m["val_macro_f1"] = compute_metrics(val["label"], pipe.predict(val["text"]))["macro_f1"]
    m["confusion_image"] = "baseline_confusion.png"
    m["examples"] = pick_examples(test["text"], test["label"], pred, proba)
    log(classification_report(test["label"], pred, target_names=LABELS, digits=4))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "labels": LABELS, "sklearn": sklearn.__version__}, MODEL_PATH)
    plot_confusion(m["confusion_matrix"], "TF-IDF + LogReg — матрица ошибок", REPORTS / "baseline_confusion.png")

    metrics = load_metrics()
    is_demo = Path(data_path).resolve() == DEMO_DATA.resolve()
    metrics["dataset"] = {
        "name": "ДЕМО-набор (сгенерирован)" if is_demo else "Online Shopping 10 Cats",
        "is_demo": is_demo, "path": str(Path(data_path).name),
        "classes": LABELS, "split": "80/10/10 (stratified, seed=42)",
        "n_train": len(train), "n_val": len(val), "n_test": len(test), **stats,
    }
    metrics["baseline"] = m
    if metrics.get("bert"):
        plot_comparison(metrics, REPORTS / "comparison.png")
        metrics["comparison_image"] = "comparison.png"
    save_metrics(metrics)
    log(f"✅ Модель: {MODEL_PATH}\n✅ Метрики: accuracy={m['accuracy']} macro_f1={m['macro_f1']}")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None)
    main(ap.parse_args().data)
