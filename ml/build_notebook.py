"""Собирает ml/notebooks/BERT_finetune_colab.ipynb (запускать не обязательно — ноутбук уже в проекте)."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# 🍓 PinMood — Fine-tuning китайской BERT на отзывах e-commerce

**Курсовая «Глубокое обучение»**: анализ тональности отзывов (Pinduoduo-style) на датасете
**Online Shopping 10 Cats** (~62 тыс. отзывов, 10 категорий товаров, метки 0 = негатив, 1 = позитив).

Что делает ноутбук:
1. Загружает и очищает данные (пустые строки, дубликаты, шум, противоречивые метки).
2. Фиксирует схему меток: **2 класса** (`0 = negative`, `1 = positive`).
3. Стратифицированный сплит **80 / 10 / 10**.
4. Бейзлайн **TF-IDF (char_wb 1–3) + LogisticRegression**.
5. Fine-tuning **hfl/chinese-roberta-wwm-ext** (или `bert-base-chinese`) с весами классов в CrossEntropyLoss,
   логирование `train_loss`, `val_loss`, `val_f1` по эпохам.
6. Графики обучения, матрицы ошибок, сравнение моделей, разбор ошибок.
7. Архив `pinmood_artifacts.zip` с папками **`saved_model/`** и **`reports/`** → распакуйте в корень проекта.

> ⚙️ Перед запуском: **Среда выполнения → Сменить среду выполнения → GPU (T4)**. Полное обучение ≈ 20–35 минут.
""")

code("""
!pip -q install -U transformers accelerate scikit-learn
!apt-get -qq install -y fonts-noto-cjk > /dev/null
import matplotlib.font_manager as fm; fm.fontManager = fm._load_fontmanager(try_read_cache=False)
""")

md("## 1. Параметры эксперимента")
code("""
MODEL_NAME = "hfl/chinese-roberta-wwm-ext"   # или "bert-base-chinese"
EPOCHS     = 3
BATCH_SIZE = 32
LR         = 2e-5
MAX_LEN    = 128
SEED       = 42
LABELS     = ["negative", "positive"]        # фиксированная схема: 2 класса
LABELS_RU  = {"negative": "Негатив", "positive": "Позитив"}

import os, random, json, re, html, unicodedata, time
import numpy as np, pandas as pd
os.makedirs("reports", exist_ok=True); os.makedirs("saved_model", exist_ok=True)
random.seed(SEED); np.random.seed(SEED)
""")

md("""
## 2. Загрузка датасета
Скрипт пробует скачать CSV с GitHub (SophonPlus/ChineseNlpCorpus). Если не получилось —
загрузите файл `online_shopping_10_cats.csv` вручную (с Kaggle) в появившееся окно.
""")
code("""
import urllib.request, zipfile, io
CSV = "online_shopping_10_cats.csv"
URLS = [
    "https://raw.githubusercontent.com/SophonPlus/ChineseNlpCorpus/master/datasets/online_shopping_10_cats/online_shopping_10_cats.zip",
    "https://github.com/SophonPlus/ChineseNlpCorpus/raw/master/datasets/online_shopping_10_cats/online_shopping_10_cats.zip",
]
if not os.path.exists(CSV):
    for u in URLS:
        try:
            data = urllib.request.urlopen(u, timeout=60).read()
            zipfile.ZipFile(io.BytesIO(data)).extractall(".")
            print("✅ скачано:", u); break
        except Exception as e:
            print("не удалось:", u, e)
if not os.path.exists(CSV):
    from google.colab import files
    print("⬆️ Загрузите online_shopping_10_cats.csv (Kaggle: 'Online Shopping 10 Cats')")
    up = files.upload(); CSV = list(up)[0]
raw = pd.read_csv(CSV)
print(raw.shape); raw.head()
""")

md("## 3. Предобработка (та же функция `clean_text`, что и в бэкенде)")
code(r'''
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_HTML_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_ALLOWED_RE = re.compile(r"[^一-鿿㐀-䶿A-Za-z0-9，。！？、；：“”‘’（）《》【】…—～·,.!?;:'\"()\[\]%+\-/ ]")
_REPEAT_PUNCT_RE = re.compile(r"([，。！？!?.,~～…])\1{3,}")

def clean_text(text):
    if text is None: return ""
    s = str(text)
    if s.lower() in {"nan", "none", "null"}: return ""
    s = html.unescape(s); s = unicodedata.normalize("NFKC", s)
    s = _HTML_RE.sub(" ", s); s = _URL_RE.sub(" ", s); s = _ALLOWED_RE.sub(" ", s)
    s = _REPEAT_PUNCT_RE.sub(r"\1\1\1", s)
    return _SPACE_RE.sub(" ", s).strip()

def is_meaningful(t, min_len=2):
    return len(re.findall(r"[一-鿿㐀-䶿A-Za-z]", t or "")) >= min_len

df = raw.dropna(subset=["review", "label"]).copy()
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df[df["label"].isin([0, 1])].copy(); df["label"] = df["label"].astype(int)
df["text"] = df["review"].map(clean_text)
df = df[df["text"].map(is_meaningful)]
after_clean = len(df)
conflict = df.groupby("text")["label"].nunique()
df = df[~df["text"].isin(conflict[conflict > 1].index)].drop_duplicates("text").reset_index(drop=True)
stats = {"raw_rows": len(raw), "after_clean": after_clean, "after_dedup": len(df),
         "class_counts": {LABELS[k]: int(v) for k, v in df["label"].value_counts().sort_index().items()}}
print(stats)
print(df.groupby("cat")["label"].agg(["count", "mean"]).rename(columns={"mean": "доля позитива"}))
''')

md("## 4. Стратифицированный сплит 80 / 10 / 10 + графики данных")
code("""
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.dpi": 130,
                     "axes.spines.top": False, "axes.spines.right": False})
PINK, PINK2, MINT = "#FF4D8D", "#FF9EBB", "#3DBE8B"

train, tmp = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
val, test  = train_test_split(tmp, test_size=0.5, stratify=tmp["label"], random_state=SEED)
train, val, test = [x.reset_index(drop=True) for x in (train, val, test)]
print(f"train={len(train)}  val={len(val)}  test={len(test)}")
for n, part in (("train", train), ("val", val), ("test", test)):
    print(n, part["label"].value_counts(normalize=True).round(3).to_dict())

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
cnt = df["label"].value_counts().sort_index()
ax[0].bar([LABELS_RU[l] for l in LABELS], cnt.values, color=[PINK, MINT]); ax[0].set_title("Баланс классов")
for i, v in enumerate(cnt.values): ax[0].text(i, v, f"{v}", ha="center", va="bottom")
ax[1].hist(df["text"].str.len().clip(upper=400), bins=40, color=PINK2); ax[1].set_title("Длина отзыва (символы)")
ax[1].axvline(MAX_LEN, color=PINK, ls="--", label=f"MAX_LEN={MAX_LEN}"); ax[1].legend()
fig.tight_layout(); fig.savefig("reports/class_balance.png", facecolor="white"); plt.show()
print("доля отзывов длиннее MAX_LEN:", round((df['text'].str.len() > MAX_LEN).mean(), 3))
""")

md("## 5. Метрики и вспомогательные функции")
code("""
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from matplotlib.colors import LinearSegmentedColormap

def compute_metrics(y, p):
    return {"accuracy": round(float(accuracy_score(y, p)), 4),
            "precision": round(float(precision_score(y, p, average="macro", zero_division=0)), 4),
            "recall": round(float(recall_score(y, p, average="macro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
            "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist()}

def plot_confusion(cm, title, out):
    cmap = LinearSegmentedColormap.from_list("pink", ["#FFF5F8", "#FFC2D6", PINK]); cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4)); ax.imshow(cm, cmap=cmap)
    names = [LABELS_RU[l] for l in LABELS]
    ax.set_xticks([0, 1], names); ax.set_yticks([0, 1], names)
    ax.set_xlabel("Предсказано"); ax.set_ylabel("Истинно"); ax.set_title(title, fontsize=11)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() * .6 else "#5A1030")
    fig.tight_layout(); fig.savefig(out, facecolor="white"); plt.show()

def pick_examples(texts, y, p, proba, n=6):
    texts, y, p = list(texts), np.asarray(y), np.asarray(p); conf = np.asarray(proba).max(1)
    ok, bad = np.where(y == p)[0], np.where(y != p)[0]
    ok, bad = ok[np.argsort(-conf[ok])][:n], bad[np.argsort(-conf[bad])][:n]
    pack = lambda idx: [{"text": texts[i], "true": LABELS[int(y[i])], "pred": LABELS[int(p[i])],
                         "confidence": round(float(conf[i]), 4)} for i in idx]
    return {"correct": pack(ok), "errors": pack(bad)}
""")

md("## 6. Бейзлайн: TF-IDF (символьные n-граммы `char_wb`) + LogisticRegression")
code("""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib, sklearn

t0 = time.time()
baseline = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2, sublinear_tf=True, max_features=300_000)),
    ("clf", LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced")),
]).fit(train["text"], train["label"])
print(f"обучение: {time.time()-t0:.1f} c")
b_proba = baseline.predict_proba(test["text"]); b_pred = b_proba.argmax(1)
m_base = compute_metrics(test["label"], b_pred)
m_base["val_macro_f1"] = compute_metrics(val["label"], baseline.predict(val["text"]))["macro_f1"]
m_base["confusion_image"] = "baseline_confusion.png"
m_base["examples"] = pick_examples(test["text"], test["label"], b_pred, b_proba)
print(classification_report(test["label"], b_pred, target_names=LABELS, digits=4))
plot_confusion(m_base["confusion_matrix"], "TF-IDF + LogReg — матрица ошибок", "reports/baseline_confusion.png")
os.makedirs("models/baseline", exist_ok=True)
joblib.dump({"pipeline": baseline, "labels": LABELS, "sklearn": sklearn.__version__}, "models/baseline/tfidf_lr.joblib")
""")

md("## 7. Fine-tuning BERT")
code("""
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

tok = AutoTokenizer.from_pretrained(MODEL_NAME)

class ReviewDS(Dataset):
    def __init__(self, d): self.t, self.y = d["text"].tolist(), d["label"].tolist()
    def __len__(self): return len(self.t)
    def __getitem__(self, i): return self.t[i], self.y[i]

def collate(batch):
    texts, ys = zip(*batch)
    enc = tok(list(texts), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor(ys); return enc

dl_tr = DataLoader(ReviewDS(train), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, num_workers=2)
dl_va = DataLoader(ReviewDS(val),   batch_size=BATCH_SIZE * 2, collate_fn=collate, num_workers=2)
dl_te = DataLoader(ReviewDS(test),  batch_size=BATCH_SIZE * 2, collate_fn=collate, num_workers=2)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}).to(device)

# учёт дисбаланса: w_c = N / (K * n_c)
counts = np.bincount(train["label"], minlength=2)
class_w = torch.tensor(len(train) / (2 * counts), dtype=torch.float, device=device)
loss_fn = torch.nn.CrossEntropyLoss(weight=class_w)
print("веса классов:", class_w.tolist())

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(dl_tr) * EPOCHS
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
scaler = torch.amp.GradScaler(enabled=device == "cuda")

def evaluate(dl):
    model.eval(); losses, probs, ys = [], [], []
    with torch.inference_mode():
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}; y = b.pop("labels")
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                logits = model(**b).logits
            losses.append(loss_fn(logits.float(), y).item())
            probs.append(torch.softmax(logits.float(), -1).cpu().numpy()); ys.append(y.cpu().numpy())
    return float(np.mean(losses)), np.concatenate(probs), np.concatenate(ys)
""")

code("""
from tqdm.auto import tqdm
history, best_f1 = [], -1
for ep in range(1, EPOCHS + 1):
    model.train(); run = []
    bar = tqdm(dl_tr, desc=f"epoch {ep}/{EPOCHS}")
    for b in bar:
        b = {k: v.to(device) for k, v in b.items()}; y = b.pop("labels")
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            loss = loss_fn(model(**b).logits.float(), y)
        opt.zero_grad(); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        run.append(loss.item()); bar.set_postfix(loss=f"{np.mean(run[-50:]):.4f}")
    vl, vp, vy = evaluate(dl_va)
    vf1 = compute_metrics(vy, vp.argmax(1))["macro_f1"]
    history.append({"epoch": ep, "train_loss": round(float(np.mean(run)), 4), "val_loss": round(vl, 4), "val_f1": vf1})
    print(history[-1])
    if vf1 > best_f1:
        best_f1 = vf1
        model.save_pretrained("saved_model"); tok.save_pretrained("saved_model")
        print("  💾 лучшая модель сохранена в saved_model/")
pd.DataFrame(history)
""")

md("## 8. Оценка на test, графики, сравнение с бейзлайном")
code("""
model = AutoModelForSequenceClassification.from_pretrained("saved_model").to(device)
_, t_proba, t_y = evaluate(dl_te); t_pred = t_proba.argmax(1)
m_bert = compute_metrics(t_y, t_pred)
m_bert.update({"checkpoint": MODEL_NAME, "epochs": EPOCHS, "max_len": MAX_LEN, "lr": LR, "batch_size": BATCH_SIZE,
               "best_val_f1": best_f1, "history": history, "curves_image": "bert_curves.png",
               "confusion_image": "bert_confusion.png",
               "examples": pick_examples(test["text"], t_y, t_pred, t_proba)})
print(classification_report(t_y, t_pred, target_names=LABELS, digits=4))
plot_confusion(m_bert["confusion_matrix"], "BERT — матрица ошибок", "reports/bert_confusion.png")

ep = [h["epoch"] for h in history]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].plot(ep, [h["train_loss"] for h in history], "o-", color=PINK, label="train_loss")
ax[0].plot(ep, [h["val_loss"] for h in history], "o-", color="#8C7AE6", label="val_loss")
ax[0].set_title("Loss по эпохам"); ax[0].legend()
ax[1].plot(ep, [h["val_f1"] for h in history], "o-", color=MINT, label="val_macro_f1")
ax[1].set_title("Macro F1 на валидации"); ax[1].legend()
for a in ax: a.grid(alpha=.25); a.set_xticks(ep); a.set_xlabel("эпоха")
fig.tight_layout(); fig.savefig("reports/bert_curves.png", facecolor="white"); plt.show()

keys = ["accuracy", "precision", "recall", "macro_f1"]; x = np.arange(4); w = .38
fig, ax = plt.subplots(figsize=(7, 3.6))
for k, (name, m, c) in enumerate([("TF-IDF + LogReg", m_base, PINK2), ("BERT", m_bert, PINK)]):
    bars = ax.bar(x + (k - .5) * w, [m[q] for q in keys], w, color=c, label=name)
    for b_, v in zip(bars, [m[q] for q in keys]): ax.text(b_.get_x() + b_.get_width()/2, v + .004, f"{v:.3f}", ha="center", fontsize=8)
ax.set_xticks(x, ["Accuracy", "Precision", "Recall", "Macro F1"])
ax.set_ylim(max(0, min(m_base[q] for q in keys) - .08), 1); ax.legend(); ax.set_title("Сравнение моделей на test")
fig.tight_layout(); fig.savefig("reports/comparison.png", facecolor="white"); plt.show()

print(pd.DataFrame({"TF-IDF + LogReg": {k: m_base[k] for k in keys}, "BERT": {k: m_bert[k] for k in keys}}))
""")

md("## 9. Разбор ошибок BERT")
code("""
err = test.assign(pred=t_pred, p_pos=t_proba[:, 1])
err = err[err["label"] != err["pred"]].copy()
err["conf"] = np.where(err["pred"] == 1, err["p_pos"], 1 - err["p_pos"])
print("ошибок:", len(err), "из", len(test))
print(err.groupby("cat").size().sort_values(ascending=False).rename("ошибок по категориям"))
err.sort_values("conf", ascending=False)[["cat", "text", "label", "pred", "conf"]].head(15)
""")

md("## 10. Сохранение артефактов → скачать и распаковать в корень проекта PinMood")
code("""
metrics = {
    "dataset": {"name": "Online Shopping 10 Cats", "is_demo": False, "path": os.path.basename(CSV),
                "classes": LABELS, "split": "80/10/10 (stratified, seed=42)",
                "n_train": len(train), "n_val": len(val), "n_test": len(test), **stats},
    "baseline": m_base, "bert": m_bert, "comparison_image": "comparison.png",
}
json.dump(metrics, open("reports/metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
json.dump({"checkpoint": MODEL_NAME, "max_len": MAX_LEN, "labels": LABELS},
          open("saved_model/training_info.json", "w"), ensure_ascii=False, indent=2)
for n, part in (("train", train), ("val", val), ("test", test)):
    os.makedirs("data/processed", exist_ok=True); part.to_csv(f"data/processed/{n}.csv", index=False, encoding="utf-8-sig")

!rm -f pinmood_artifacts.zip && zip -qr pinmood_artifacts.zip saved_model reports models
!du -sh pinmood_artifacts.zip
from google.colab import files
files.download("pinmood_artifacts.zip")
""")

md("""
### Что дальше
1. Распакуйте `pinmood_artifacts.zip` в корень проекта (с заменой файлов) — появятся `saved_model/`, `reports/`, `models/`.
2. Перезапустите сервер — в шапке сайта будет **BERT · online**, а вкладка «О модели» покажет реальные метрики.
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).parent / "notebooks" / "BERT_finetune_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", out)
