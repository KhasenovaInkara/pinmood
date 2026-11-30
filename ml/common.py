"""Общие функции ML-части: загрузка, предобработка, сплит, метрики, графики."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.text_utils import clean_text, is_meaningful  # noqa: E402

REAL_DATA = ROOT / "data" / "raw" / "online_shopping_10_cats.csv"
DEMO_DATA = ROOT / "data" / "demo" / "demo_reviews.csv"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
METRICS_JSON = REPORTS / "metrics.json"

# ===== Схема меток зафиксирована явно: 2 класса =====
LABELS = ["negative", "positive"]           # индекс = id класса
LABELS_RU = {"negative": "Негатив", "positive": "Позитив"}
SEED = 42


def default_data_path() -> Path:
    if REAL_DATA.exists():
        return REAL_DATA
    if not DEMO_DATA.exists():
        from ml.make_demo_dataset import build  # noqa
        DEMO_DATA.parent.mkdir(parents=True, exist_ok=True)
        build().to_csv(DEMO_DATA, index=False, encoding="utf-8-sig")
    return DEMO_DATA


def read_csv_any(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Не удалось прочитать {path}")


def load_and_preprocess(path: Path) -> tuple[pd.DataFrame, dict]:
    """Очистка: пустые строки, шум, дубликаты, противоречивые метки -> 2 класса (0/1)."""
    df = read_csv_any(path)
    text_col = "review" if "review" in df.columns else df.columns[-1]
    stats = {"raw_rows": int(len(df))}

    df = df.rename(columns={text_col: "review"})
    df = df.dropna(subset=["review", "label"]).copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    df["text"] = df["review"].map(clean_text)
    df = df[df["text"].map(is_meaningful)]
    stats["after_clean"] = int(len(df))

    # тексты, встречающиеся с разными метками, — шум, удаляем полностью
    conflict = df.groupby("text")["label"].nunique()
    df = df[~df["text"].isin(conflict[conflict > 1].index)]
    df = df.drop_duplicates("text")
    stats["after_dedup"] = int(len(df))
    stats["class_counts"] = {LABELS[k]: int(v) for k, v in df["label"].value_counts().sort_index().items()}
    keep = ["text", "label"] + (["cat"] if "cat" in df.columns else [])
    return df[keep].reset_index(drop=True), stats


def split(df: pd.DataFrame):
    """Стратифицированный сплит 80/10/10."""
    train, tmp = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(tmp, test_size=0.5, stratify=tmp["label"], random_state=SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def pick_examples(texts, y_true, y_pred, proba, n=6) -> dict:
    texts, y_true, y_pred = list(texts), np.asarray(y_true), np.asarray(y_pred)
    conf = np.asarray(proba).max(axis=1)
    ok = np.where(y_true == y_pred)[0]
    bad = np.where(y_true != y_pred)[0]
    ok = ok[np.argsort(-conf[ok])][:n]
    bad = bad[np.argsort(-conf[bad])][:n]

    def pack(idx):
        return [{"text": texts[i], "true": LABELS[int(y_true[i])], "pred": LABELS[int(y_pred[i])],
                 "confidence": round(float(conf[i]), 4)} for i in idx]
    return {"correct": pack(ok), "errors": pack(bad)}


# ---------------- графики ----------------
PINK = "#FF4D8D"
PINK2 = "#FF9EBB"
MINT = "#3DBE8B"


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    wanted = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "Noto Sans CJK JP",
              "WenQuanYi Zen Hei", "Arial Unicode MS"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in wanted if f in have] + ["DejaVu Sans"]
    plt.rcParams.update({"font.sans-serif": fonts, "font.family": "sans-serif",
                         "axes.unicode_minus": False, "figure.dpi": 130,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def plot_confusion(cm, title: str, out: Path):
    plt = setup_matplotlib()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("pink", ["#FFF5F8", "#FFC2D6", PINK])
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap=cmap)
    names = [LABELS_RU[l] for l in LABELS]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истинно")
    ax.set_title(title, fontsize=11)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() * 0.6 else "#5A1030", fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def plot_history(history: list[dict], out: Path):
    plt = setup_matplotlib()
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(ep, [h["train_loss"] for h in history], "o-", color=PINK, label="train_loss")
    ax[0].plot(ep, [h["val_loss"] for h in history], "o-", color="#8C7AE6", label="val_loss")
    ax[0].set_title("Loss по эпохам")
    ax[0].set_xlabel("эпоха")
    ax[0].legend()
    ax[1].plot(ep, [h["val_f1"] for h in history], "o-", color=MINT, label="val_macro_f1")
    ax[1].set_title("Macro F1 на валидации")
    ax[1].set_xlabel("эпоха")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.25)
        a.set_xticks(ep)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def plot_comparison(metrics: dict, out: Path):
    plt = setup_matplotlib()
    keys = ["accuracy", "precision", "recall", "macro_f1"]
    models = [m for m in ("baseline", "bert") if metrics.get(m)]
    x = np.arange(len(keys))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = {"baseline": PINK2, "bert": PINK}
    names = {"baseline": "TF-IDF + LogReg", "bert": "BERT"}
    for k, m in enumerate(models):
        vals = [metrics[m][key] for key in keys]
        bars = ax.bar(x + (k - (len(models) - 1) / 2) * w, vals, w, color=colors[m], label=names[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["Accuracy", "Precision", "Recall", "Macro F1"])
    lo = min(metrics[m][k] for m in models for k in keys)
    ax.set_ylim(max(0, lo - 0.08), 1.0)
    ax.set_title("Сравнение моделей на test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


# ---------------- metrics.json ----------------
def load_metrics() -> dict:
    if METRICS_JSON.exists():
        return json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    return {}


def save_metrics(data: dict):
    REPORTS.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
