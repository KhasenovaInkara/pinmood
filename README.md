# 🍓 PinMood: аналитика отзывов Pinduoduo на базе BERT

📘 **Пошаговая инструкция запуска — в файле `ИНСТРУКЦИЯ.md`.**

Курсовой проект по дисциплине **«Глубокое обучение»**.
Модель определяет тональность китайских отзывов с маркетплейса (позитив / негатив). В проекте сравниваются
дообученная **BERT** (`hfl/chinese-roberta-wwm-ext` / `bert-base-chinese`) и бейзлайн **TF-IDF + LogisticRegression**.
Всё это упаковано в веб-приложение: бэкенд на **FastAPI** и лёгкий фронтенд на HTML, CSS и JS в стиле «дофаминового минимализма».

---

## ⚡ Быстрый старт (VS Code, Windows)

1. Установите **Python 3.10–3.12** с [python.org](https://www.python.org/downloads/) и при установке
   отметьте галочку **Add python.exe to PATH**.
2. Распакуйте архив и откройте папку `pinmood` в VS Code (**File → Open Folder**).
   Согласитесь установить рекомендованные расширения (Python, Jupyter).
3. Запустите **один** из вариантов:
   * дважды кликните **`run.bat`**: он сам создаст `.venv`, установит зависимости и откроет сайт;
   * **или** в VS Code: `Terminal → Run Task… → 1. Создать .venv и установить зависимости`, затем
     `Ctrl+Shift+P → Python: Select Interpreter → .venv`, затем **F5** (конфигурация «🍓 PinMood: запустить сервер»).
4. Откройте в браузере **http://127.0.0.1:8000**. Документация API доступна на **http://127.0.0.1:8000/docs**.

> Первая установка занимает 3–10 минут (большая часть времени уходит на `torch`). Если `torch` не ставится,
> выполните `pip install -r requirements-lite.txt`: сайт будет работать на бейзлайне.

Ручной запуск из терминала:
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.app.main:app --reload
```

### Как приложение выбирает модель
| Что лежит в проекте | Чем работает сервер |
|---|---|
| `saved_model/` с весами BERT + установлен torch | **BERT** (в шапке сайта: «BERT · online») |
| `saved_model/` пуст | бейзлайн TF-IDF + LogReg из `models/baseline/` |
| `models/baseline/tfidf_lr.joblib` не загрузился (например, другая версия sklearn) | бейзлайн переобучается на демо-данных за 1–2 секунды |

Сразу после распаковки сайт работает на **бейзлайне**. Чтобы включить BERT, выполните шаги ниже.

---

## 🧠 Обучение BERT в Google Colab (≈30 минут)

1. Откройте [colab.research.google.com](https://colab.research.google.com) → **Загрузить** →
   `ml/notebooks/BERT_finetune_colab.ipynb`.
2. **Среда выполнения → Сменить среду выполнения → GPU T4**.
3. **Среда выполнения → Выполнить все**. Ноутбук сам скачает датасет *Online Shopping 10 Cats*. Если скачать
   не получится, он попросит загрузить CSV с Kaggle.
4. В конце скачается **`pinmood_artifacts.zip`**. Распакуйте его в корень проекта с заменой файлов:
   появятся `saved_model/` (веса и токенизатор), `reports/` (метрики и графики) и `models/` (бейзлайн на тех же данных).
5. Перезапустите сервер. Теперь он работает на BERT, а во вкладке «О модели» видны реальные метрики.

Если есть локальная GPU, можно обучить без Colab:
```bash
python ml/train_baseline.py --data data/raw/online_shopping_10_cats.csv   # очистка + сплит + бейзлайн
python ml/train_bert.py --model hfl/chinese-roberta-wwm-ext --epochs 3
```

---

## 📁 Структура проекта
```
pinmood/
├── backend/app/
│   ├── main.py               # FastAPI: lifespan, CORS, эндпоинты, раздача фронтенда
│   ├── config.py             # настройки (.env)
│   ├── schemas.py            # Pydantic-схемы запросов и ответов
│   └── services/
│       ├── model_service.py  # загрузка BERT / бейзлайна, инференс
│       ├── batch.py          # пакетный CSV-анализ, KPI, красные флаги, экспорт
│       ├── translator.py     # zh→ru: Google → MyMemory → понятная ошибка
│       ├── text_utils.py     # очистка текста (общая для обучения и инференса)
│       └── examples.py       # примеры для кнопок быстрой подстановки
├── frontend/                 # index.html + css/styles.css + js/app.js (Chart.js из CDN)
├── ml/
│   ├── notebooks/BERT_finetune_colab.ipynb   # ГЛАВНЫЙ ноутбук: бейзлайн + BERT + графики
│   ├── common.py             # загрузка, очистка, сплит 80/10/10, метрики, графики
│   ├── train_baseline.py     # TF-IDF char_wb + LogReg
│   ├── train_bert.py         # fine-tuning BERT (локальная версия ноутбука)
│   ├── make_demo_dataset.py  # генератор демо-набора (для запуска без интернета)
│   └── build_notebook.py     # пересборка .ipynb
├── data/
│   ├── raw/                  # сюда online_shopping_10_cats.csv
│   ├── demo/demo_reviews.csv # демо-набор
│   └── examples/pinduoduo_sample_reviews.csv  # пример выгрузки для вкладки «Пакетный CSV»
├── models/baseline/          # tfidf_lr.joblib
├── saved_model/              # веса BERT после Colab
├── reports/                  # metrics.json, матрицы ошибок, кривые обучения
├── .vscode/                  # запуск по F5, задачи, рекомендованные расширения
├── run.bat / run.sh          # запуск одной кнопкой
└── requirements.txt / requirements-lite.txt
```

---

## 🔌 REST API

| Метод | Путь | Описание |
|---|---|---|
| GET | `/health` | статус сервиса, загружены ли модель и токенизатор, какая модель основная |
| POST | `/api/predict` | анализ одного отзыва |
| POST | `/api/predict-batch` | пакетный анализ CSV (multipart/form-data) |
| GET | `/api/download/{job_id}?format=csv\|json` | скачать размеченный результат |
| GET | `/api/model-info` | метрики Baseline vs BERT и список графиков |
| GET | `/api/examples`, `/api/sample-csv` | примеры отзывов и пример CSV |

**`POST /api/predict`**
```json
// запрос
{"text": "收到的裙子尺码偏小两码，线头很多", "translate": true, "compare": true}
// ответ
{
  "model": "bert", "label": "negative", "label_ru": "Негатив", "sentiment": "negative",
  "confidence": 0.9931, "probabilities": {"negative": 0.9931, "positive": 0.0069},
  "is_uncertain": false,
  "translation": {"text": "Платье пришло на два размера меньше...", "ok": true, "source": "google"},
  "compare": {"model": "baseline", "label": "negative", "...": "..."},
  "latency_ms": 41.2
}
```

**`POST /api/predict-batch`**: поля формы `file` (.csv), `text_column` (необязательно, по умолчанию определяется
автоматически), `translate` (true/false), `top_n` (1–50). Ответ содержит `summary` (всего отзывов, доли
позитива, негатива и спорных, индекс удовлетворённости, гистограмму P(негатив)), `red_flags` (топ негативных
отзывов с переводом), `records` (все строки) и ссылки `download`.

---

## 🧪 Решения, зафиксированные для отчёта

* **Схема меток: 2 класса.** `0 = negative`, `1 = positive`, как в Online Shopping 10 Cats.
  Если максимальная вероятность меньше `0.65` (параметр `UNCERTAIN_THRESHOLD`), отзыв помечается
  лавандовым бейджем **«Спорный»**. Это зона неуверенности модели, а не третий класс.
* **Предобработка:** удаление пустых строк, HTML, URL, эмодзи и мусорных символов, нормализация NFKC,
  схлопывание повторов пунктуации, удаление дубликатов и текстов с противоречивыми метками.
* **Сплит:** стратифицированный, 80 / 10 / 10, `random_state=42`.
* **Бейзлайн:** `TfidfVectorizer(analyzer="char_wb", ngram_range=(1,3))` + `LogisticRegression(class_weight="balanced")`.
  Символьные n-граммы позволяют обойтись без сегментации китайского текста (jieba).
* **BERT:** `hfl/chinese-roberta-wwm-ext`, max_len 128, batch 32, lr 2e-5, 3 эпохи, AdamW + linear warmup (10%),
  fp16 (AMP), клиппинг градиента 1.0. Для учёта дисбаланса классов используется `CrossEntropyLoss(weight=N/(K·n_c))`.
  Сохраняется лучшая эпоха по val macro-F1.
* **Метрики на test:** Accuracy, Precision, Recall, Macro F1, матрица ошибок.
* **Индекс удовлетворённости (доверия)** = средняя P(позитив) по отзывам × 100.

### Материалы для отчёта (появятся в `reports/` после Colab)
`metrics.json`, `class_balance.png`, `baseline_confusion.png`, `bert_confusion.png`, `bert_curves.png`,
`comparison.png`. Таблица ошибок по категориям и подборки удачных и ошибочных предсказаний есть в ноутбуке
(раздел 9) и во вкладке «О модели».

> ⚠️ Метрики, которые лежат в `reports/` сразу после распаковки, посчитаны на **сгенерированном демо-наборе**
> (100% на синтетике). Это нужно только для запуска «из коробки». Для отчёта используйте цифры из Colab.

---

## 🛠 Частые проблемы
* **«python не является командой»**: переустановите Python с галочкой *Add to PATH*.
* **Сайт открылся, но пишет «сервер offline»**: сервер ещё запускается, обновите страницу через пару секунд.
* **Перевод недоступен**: нет интернета. Сначала пробуется Google Translate, затем запасной MyMemory (около 5000 символов в день бесплатно). Анализ работает и без перевода, а для встроенных примеров есть офлайн-перевод. Причина ошибки пишется в терминал сервера.
* **Графики не отображаются**: Chart.js грузится из интернета. Без сети включаются упрощённые графики.
* **Порт 8000 занят**: `uvicorn backend.app.main:app --port 8001`.
