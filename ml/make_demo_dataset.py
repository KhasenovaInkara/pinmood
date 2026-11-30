"""Генератор небольшого ДЕМО-датасета китайских отзывов.

Зачем: чтобы проект запускался «из коробки» без интернета и Kaggle.
Структура совпадает с Online Shopping 10 Cats: колонки cat, label, review
(label: 1 — позитив, 0 — негатив).

ВАЖНО для отчёта: метрики на этом наборе НЕ являются итоговыми. Итоговые цифры
получаются в ноутбуке ml/notebooks/BERT_finetune_colab.ipynb на реальном датасете.

Запуск:  python ml/make_demo_dataset.py
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "demo" / "demo_reviews.csv"

CATS = {
    "衣服": ["衣服", "裙子", "外套", "T恤", "裤子", "毛衣"],
    "手机": ["手机", "手机壳", "充电器", "数据线", "耳机"],
    "水果": ["水果", "苹果", "橙子", "芒果", "猕猴桃", "车厘子"],
    "洗发水": ["洗发水", "沐浴露", "护发素", "洗面奶"],
    "书籍": ["书", "这本书", "绘本", "教材"],
    "平板": ["平板", "平板电脑", "键盘", "鼠标"],
    "热水器": ["热水器", "电水壶", "吹风机", "电饭煲"],
    "蒙牛": ["牛奶", "酸奶", "零食", "坚果"],
    "计算机": ["电脑", "笔记本", "显示器", "U盘"],
    "家居": ["杯子", "毛巾", "床单", "收纳盒", "拖鞋"],
}

POS_ASPECTS = [
    "质量很好", "质量非常好", "做工精细", "和描述的一模一样", "性价比超高", "物超所值",
    "物流很快", "发货速度快", "包装很用心", "包装完好", "颜色很正", "尺码标准",
    "味道很好", "很新鲜", "非常甜", "效果不错", "很好用", "手感很好", "材质舒服",
    "客服态度很好", "价格实惠", "拼单很划算", "孩子很喜欢", "家人都说好", "没有色差",
    "运行流畅", "续航给力", "声音清晰", "清洗干净", "很耐用",
]
POS_ENDINGS = [
    "下次还会回购", "推荐购买", "五星好评", "非常满意", "值得购买", "会推荐给朋友",
    "很开心", "好评", "超出预期", "已经回购了", "满意",
]
NEG_ASPECTS = [
    "质量太差", "做工粗糙", "和图片完全不一样", "有严重色差", "尺码偏小", "尺码偏大两码",
    "线头很多", "有破洞", "收到就是坏的", "用了两天就坏了", "物流太慢", "等了十天才到",
    "包装破损", "快递暴力运输", "味道很怪", "不新鲜", "烂了好几个", "很酸", "一股异味",
    "客服不理人", "客服态度差", "退货很麻烦", "少发了一件", "发错货了", "是假货",
    "充不进电", "卡顿严重", "发热严重", "漏水", "掉色严重", "起球", "有划痕",
]
NEG_ENDINGS = [
    "太失望了", "不会再买了", "差评", "千万别买", "浪费钱", "后悔购买", "申请退货了",
    "要求退款", "非常生气", "垃圾", "不推荐",
]
OPEN = ["", "", "", "收到了，", "第一次在拼多多买，", "买给家人的，", "用了一周，", "说实话，"]


def pos_review(rnd: random.Random, item: str) -> str:
    a = rnd.sample(POS_ASPECTS, k=rnd.randint(1, 3))
    s = rnd.choice(OPEN) + item + "，" + "，".join(a)
    if rnd.random() < 0.35:
        s += "，虽然" + rnd.choice(["物流慢了一点", "包装简单", "有点小瑕疵", "价格不算最低"]) + "，但是整体很好"
    return s + "，" + rnd.choice(POS_ENDINGS) + rnd.choice(["！", "。", "！！", "~"])


def neg_review(rnd: random.Random, item: str) -> str:
    a = rnd.sample(NEG_ASPECTS, k=rnd.randint(1, 3))
    s = rnd.choice(OPEN) + item + rnd.choice(["，", "真的", "实在"]) + "，".join(a)
    if rnd.random() < 0.35:
        s += "，虽然" + rnd.choice(["价格便宜", "发货快", "包装还行", "样子好看"]) + "，但是根本没法用"
    return s + "，" + rnd.choice(NEG_ENDINGS) + rnd.choice(["！", "。", "！！！", "..."])


def build(n_per_class: int = 1800, seed: int = 42) -> pd.DataFrame:
    rnd = random.Random(seed)
    rows = []
    cats = list(CATS)
    for _ in range(n_per_class):
        c = rnd.choice(cats)
        rows.append({"cat": c, "label": 1, "review": pos_review(rnd, rnd.choice(CATS[c]))})
        c = rnd.choice(cats)
        rows.append({"cat": c, "label": 0, "review": neg_review(rnd, rnd.choice(CATS[c]))})
    df = pd.DataFrame(rows).drop_duplicates("review").sample(frac=1, random_state=seed)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Сохранено {len(df)} отзывов -> {OUT}")
    print(df["label"].value_counts())
