"""Fine-tuning китайской BERT (локально, если есть GPU). То же самое делает Colab-ноутбук.

    pip install -r requirements.txt
    python ml/train_baseline.py --data data/raw/online_shopping_10_cats.csv   # создаст сплит
    python ml/train_bert.py --model hfl/chinese-roberta-wwm-ext --epochs 3

Сохраняет веса и токенизатор в saved_model/ — бэкенд подхватит их автоматически.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.common import (LABELS, PROCESSED, REPORTS, ROOT, SEED, compute_metrics,  # noqa: E402
                       load_metrics, pick_examples, plot_comparison, plot_confusion,
                       plot_history, save_metrics)

SAVE_DIR = ROOT / "saved_model"


def main(a):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    if not (PROCESSED / "train.csv").exists():
        sys.exit("Нет data/processed/train.csv — сначала запустите ml/train_baseline.py --data ...")
    train, val, test = (pd.read_csv(PROCESSED / f"{n}.csv") for n in ("train", "val", "test"))
    if a.limit:
        train = train.sample(min(a.limit, len(train)), random_state=SEED)

    tok = AutoTokenizer.from_pretrained(a.model)

    class DS(Dataset):
        def __init__(self, df):
            self.t, self.y = df["text"].astype(str).tolist(), df["label"].astype(int).tolist()

        def __len__(self):
            return len(self.t)

        def __getitem__(self, i):
            return self.t[i], self.y[i]

    def collate(batch):
        texts, ys = zip(*batch)
        enc = tok(list(texts), truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(ys)
        return enc

    dl_tr = DataLoader(DS(train), batch_size=a.bs, shuffle=True, collate_fn=collate)
    dl_va = DataLoader(DS(val), batch_size=a.bs * 2, collate_fn=collate)
    dl_te = DataLoader(DS(test), batch_size=a.bs * 2, collate_fn=collate)

    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=2, id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)}).to(device)

    # веса классов против дисбаланса: w_c = N / (K * n_c)
    counts = np.bincount(train["label"], minlength=2)
    w = torch.tensor(len(train) / (2 * counts), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    print("class weights:", w.tolist())

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = len(dl_tr) * a.epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    def evaluate(dl):
        model.eval()
        losses, probs, ys = [], [], []
        with torch.inference_mode():
            for b in dl:
                b = {k: v.to(device) for k, v in b.items()}
                y = b.pop("labels")
                with torch.autocast(device_type=device, enabled=device == "cuda"):
                    logits = model(**b).logits
                losses.append(loss_fn(logits.float(), y).item())
                probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
                ys.append(y.cpu().numpy())
        return float(np.mean(losses)), np.concatenate(probs), np.concatenate(ys)

    history, best = [], -1
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, run = time.time(), []
        for step, b in enumerate(dl_tr, 1):
            b = {k: v.to(device) for k, v in b.items()}
            y = b.pop("labels")
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(model(**b).logits.float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            run.append(loss.item())
            if step % 100 == 0:
                print(f"  ep{ep} step {step}/{len(dl_tr)} loss={np.mean(run[-100:]):.4f}")
        vl, vp, vy = evaluate(dl_va)
        vf1 = compute_metrics(vy, vp.argmax(1))["macro_f1"]
        history.append({"epoch": ep, "train_loss": round(float(np.mean(run)), 4),
                        "val_loss": round(vl, 4), "val_f1": vf1})
        print(f"epoch {ep}: train_loss={np.mean(run):.4f} val_loss={vl:.4f} val_f1={vf1:.4f} ({time.time()-t0:.0f}s)")
        if vf1 > best:
            best = vf1
            SAVE_DIR.mkdir(exist_ok=True)
            model.save_pretrained(SAVE_DIR)
            tok.save_pretrained(SAVE_DIR)
            print("  💾 лучшая модель сохранена в saved_model/")

    model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR).to(device)
    _, tp, ty = evaluate(dl_te)
    pred = tp.argmax(1)
    m = compute_metrics(ty, pred)
    m.update({"checkpoint": a.model, "epochs": a.epochs, "max_len": a.max_len, "lr": a.lr,
              "batch_size": a.bs, "best_val_f1": best, "history": history,
              "curves_image": "bert_curves.png", "confusion_image": "bert_confusion.png",
              "examples": pick_examples(test["text"], ty, pred, tp)})
    plot_history(history, REPORTS / "bert_curves.png")
    plot_confusion(m["confusion_matrix"], "BERT — матрица ошибок", REPORTS / "bert_confusion.png")
    metrics = load_metrics()
    metrics["bert"] = m
    if metrics.get("baseline"):
        plot_comparison(metrics, REPORTS / "comparison.png")
        metrics["comparison_image"] = "comparison.png"
    save_metrics(metrics)
    (SAVE_DIR / "training_info.json").write_text(json.dumps(
        {"checkpoint": a.model, "max_len": a.max_len, "labels": LABELS}, ensure_ascii=False, indent=2))
    print("✅ test:", {k: m[k] for k in ("accuracy", "precision", "recall", "macro_f1")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hfl/chinese-roberta-wwm-ext",
                    help="или bert-base-chinese")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="ограничить train (для быстрой проверки на CPU)")
    main(ap.parse_args())
