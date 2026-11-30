/* =========================================================
   PinMood — фронтенд (Vanilla JS, без сборки)
   ========================================================= */
"use strict";

// Если страница открыта не с FastAPI (file:// или Live Server), обращаемся к API на 8000 порту
const API_BASE = (() => {
  const saved = localStorage.getItem("pinmood_api");
  if (saved) return saved.replace(/\/$/, "");
  if (location.protocol === "file:") return "http://127.0.0.1:8000";
  if (location.port && location.port !== "8000" && ["5500", "5173", "3000", "8080"].includes(location.port))
    return "http://127.0.0.1:8000";
  return "";
})();

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;

const SENT = {
  positive: { ru: "Позитив", emoji: "😍", caption: "Покупатель доволен", color: "#3DBE8B" },
  negative: { ru: "Негатив", emoji: "😤", caption: "Красный флаг — покупатель недоволен", color: "#FF5A6E" },
  neutral:  { ru: "Спорный", emoji: "🤔", caption: "Модель сомневается — стоит перечитать", color: "#A897F0" },
  skipped:  { ru: "Пропущен", emoji: "·", caption: "", color: "#ccc" },
};
const MODEL_NAME = { bert: "BERT", baseline: "TF-IDF + LogReg" };
const state = { health: null, file: null, batch: null, filter: "all", query: "", shown: 0, charts: {} };

/* ---------------- utils ---------------- */
async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(API_BASE + path, opts);
  } catch {
    throw new Error("Сервер недоступен. Запустите бэкенд: uvicorn backend.app.main:app");
  }
  if (!res.ok) {
    let msg = `Ошибка ${res.status}`;
    try {
      const j = await res.json();
      msg = typeof j.detail === "string" ? j.detail : (j.detail?.[0]?.msg || msg);
    } catch { /* ignore */ }
    throw new Error(msg);
  }
  return res.json();
}

function toast(text, type = "") {
  const t = document.createElement("div");
  t.className = `toast ${type ? "toast--" + type : ""}`;
  t.textContent = text;
  $("#toasts").append(t);
  setTimeout(() => { t.style.opacity = "0"; t.style.transition = "opacity .4s"; }, 3600);
  setTimeout(() => t.remove(), 4100);
}

function setLoading(btn, on) {
  btn.classList.toggle("is-loading", on);
  btn.disabled = on;
}

function countUp(el, to, { suffix = "", decimals = 0, ms = 900 } = {}) {
  const start = performance.now();
  const step = (now) => {
    const k = Math.min(1, (now - start) / ms);
    const e = 1 - Math.pow(1 - k, 3);
    el.textContent = (to * e).toFixed(decimals) + suffix;
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function confetti(host) {
  const items = ["🍓", "💖", "✨", "🌸", "💚"];
  for (let i = 0; i < 16; i++) {
    const s = document.createElement("span");
    s.className = "confetti";
    s.textContent = items[i % items.length];
    const a = Math.random() * Math.PI * 2, r = 110 + Math.random() * 120;
    s.style.setProperty("--tx", `${Math.cos(a) * r}px`);
    s.style.setProperty("--ty", `${Math.sin(a) * r - 40}px`);
    s.style.setProperty("--r", `${Math.random() * 360}deg`);
    host.append(s);
    setTimeout(() => s.remove(), 1300);
  }
}

/* ---------------- tabs ---------------- */
function moveGlider() {
  const active = $(".tab.is-active");
  const g = $(".tabs__glider");
  if (!active || !g) return;
  g.style.width = active.offsetWidth + "px";
  g.style.transform = `translateX(${active.offsetLeft - 6}px)`;
}

function openTab(name) {
  $$(".tab").forEach((t) => t.classList.toggle("is-active", t.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("is-active", p.id === `tab-${name}`));
  moveGlider();
  if (name === "about") loadAbout();
  history.replaceState(null, "", `#${name}`);
}

/* ---------------- health ---------------- */
async function checkHealth() {
  const el = $("#status");
  try {
    const h = await api("/health");
    state.health = h;
    el.className = "status is-ok";
    const name = MODEL_NAME[h.primary] || h.primary;
    $(".status__text", el).textContent = `${name} · online`;
    el.title = h.errors?.bert ? `BERT: ${h.errors.bert}` : "Модель загружена";
    $("#heroModel").textContent = h.primary === "bert" ? "BERT" : "Baseline (BERT не загружен)";
    $("#optCompare").closest(".switch").classList.toggle("hidden", Object.keys(h.loaded).length < 2);
  } catch {
    el.className = "status is-bad";
    $(".status__text", el).textContent = "сервер offline";
  }
}

/* ---------------- single review ---------------- */
async function loadExamples() {
  let list;
  try { list = await api("/api/examples"); } catch { return; }
  const box = $("#examples");
  box.innerHTML = "";
  list.forEach((ex) => {
    const b = document.createElement("button");
    b.className = "ex-btn";
    b.innerHTML = `<span>${ex.emoji}</span>${esc(ex.title)}`;
    b.onclick = () => {
      $("#reviewInput").value = ex.text;
      updateCount();
      predict();
    };
    box.append(b);
  });
}

function updateCount() {
  $("#charCount").textContent = `${$("#reviewInput").value.length} / 5000`;
}

function showResultState(which) {
  $("#resultEmpty").classList.toggle("hidden", which !== "empty");
  $("#resultLoading").classList.toggle("hidden", which !== "loading");
  $("#resultBody").classList.toggle("hidden", which !== "body");
}

async function predict() {
  const text = $("#reviewInput").value.trim();
  if (!text) { toast("Сначала введите отзыв 🙂"); $("#reviewInput").focus(); return; }
  const btn = $("#btnPredict");
  setLoading(btn, true);
  showResultState("loading");
  try {
    const r = await api("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, translate: $("#optTranslate").checked, compare: $("#optCompare").checked }),
    });
    renderResult(r);
  } catch (e) {
    showResultState("empty");
    toast(e.message, "error");
  } finally {
    setLoading(btn, false);
  }
}

function probRows(probs) {
  return ["positive", "negative"].map((k) => `
    <div class="prob__row">
      <span>${SENT[k].emoji} ${SENT[k].ru}</span>
      <div class="prob__track"><div class="prob__fill prob__fill--${k}" data-w="${probs[k] * 100}"></div></div>
      <span class="prob__val">${pct(probs[k], 1)}</span>
    </div>`).join("");
}

function renderResult(r) {
  const s = SENT[r.sentiment];
  showResultState("body");
  const emoji = $("#resEmoji");
  emoji.textContent = s.emoji;
  emoji.style.animation = "none"; void emoji.offsetWidth; emoji.style.animation = "";
  emoji.style.background = { positive: "#DDF6EA", negative: "#FFE0E3", neutral: "#EEE8FF" }[r.sentiment];

  const badge = $("#resBadge");
  badge.className = `badge badge--${r.sentiment}`;
  badge.textContent = r.sentiment === "neutral" ? `🤔 Спорный · скорее ${r.label === "positive" ? "позитив" : "негатив"}` : `${s.emoji} ${s.ru}`;
  $("#resCaption").textContent = s.caption;

  const ring = $("#resRing");
  ring.className = `ring is-${r.sentiment}`;
  ring.style.setProperty("--p", 0);
  const target = Math.round(r.confidence * 100);
  countUp($("#resConf"), target, { suffix: "%" });
  let p = 0;
  const tick = () => { p = Math.min(target, p + 3); ring.style.setProperty("--p", p); if (p < target) requestAnimationFrame(tick); };
  requestAnimationFrame(tick);

  $("#resProbs").innerHTML = probRows(r.probabilities);
  requestAnimationFrame(() => $$("#resProbs .prob__fill").forEach((f) => (f.style.width = f.dataset.w + "%")));

  const trBox = $("#resTranslation");
  if (r.translation) {
    trBox.classList.remove("hidden");
    const ok = r.translation.ok;
    trBox.classList.toggle("is-error", !ok);
    $("#resTrText").textContent = ok ? r.translation.text : `Перевод недоступен: ${r.translation.error}`;
    const SRC = { offline: "встроенный перевод примера", google: "Google Translate", mymemory: "MyMemory (запасной переводчик)", cache: "из кэша" };
    $("#resTrSource").textContent = ok ? (SRC[r.translation.source] || r.translation.source) : "";
  } else {
    trBox.classList.add("hidden");
  }

  const cmp = $("#resCompare");
  if (r.compare) {
    const c = r.compare;
    const agree = c.label === r.label;
    cmp.classList.remove("hidden");
    cmp.innerHTML = `
      <span>⚖️ <b>${MODEL_NAME[c.model]}</b> считает:</span>
      <span class="badge badge--sm badge--${c.sentiment}">${SENT[c.sentiment].ru}</span>
      <span class="muted small">P(позитив) = ${pct(c.probabilities.positive, 1)}</span>
      <span class="agree" style="color:${agree ? "var(--pos-tx)" : "var(--neg-tx)"}">${agree ? "✓ модели согласны" : "✗ модели расходятся"}</span>`;
  } else {
    cmp.classList.add("hidden");
  }
  $("#resMeta").textContent = `Модель: ${MODEL_NAME[r.model]} · инференс ${r.latency_ms} мс · порог «спорного» < ${Math.round((state.health?.uncertain_threshold ?? .65) * 100)}%`;
  if (r.sentiment === "positive") confetti($("#resultCard"));
}

/* ---------------- batch CSV ---------------- */
const TEXT_HINTS = ["review", "reviews", "text", "comment", "comments", "content", "评论", "评价", "内容", "отзыв", "текст"];

function parseHeader(line) {
  const delim = [",", ";", "\t", "|"].map((d) => [d, line.split(d).length]).sort((a, b) => b[1] - a[1])[0][0];
  const out = []; let cur = "", q = false;
  for (const ch of line) {
    if (ch === '"') q = !q;
    else if (ch === delim && !q) { out.push(cur.trim()); cur = ""; }
    else cur += ch;
  }
  out.push(cur.trim());
  return out.filter(Boolean);
}

async function onFile(file) {
  if (!file) return;
  if (!/\.(csv|txt)$/i.test(file.name)) { toast("Нужен файл .csv", "error"); return; }
  state.file = file;
  const chip = $("#fileChip");
  chip.classList.remove("hidden");
  chip.innerHTML = `📎 ${esc(file.name)} <span class="muted">${(file.size / 1024).toFixed(1)} КБ</span>`;
  $("#btnBatch").disabled = false;

  const sel = $("#colSelect");
  sel.innerHTML = `<option value="">✨ Определить автоматически</option>`;
  try {
    const head = await file.slice(0, 65536).text();
    const first = head.replace(/^﻿/, "").split(/\r?\n/)[0];
    const cols = parseHeader(first);
    const garbled = cols.some((c) => c.includes("�"));
    if (!garbled) {
      cols.forEach((c) => sel.insertAdjacentHTML("beforeend", `<option value="${esc(c)}">${esc(c)}</option>`));
      const hint = cols.find((c) => TEXT_HINTS.includes(c.toLowerCase()));
      if (hint) sel.value = hint;
    }
  } catch { /* оставим автоопределение */ }
}

async function runBatch() {
  if (!state.file) return;
  const btn = $("#btnBatch");
  setLoading(btn, true);
  $("#batchProgress").classList.remove("hidden");
  const fd = new FormData();
  fd.append("file", state.file);
  if ($("#colSelect").value) fd.append("text_column", $("#colSelect").value);
  fd.append("translate", $("#batchTranslate").checked);
  fd.append("top_n", $("#topN").value);
  try {
    const r = await api("/api/predict-batch", { method: "POST", body: fd });
    state.batch = r;
    renderBatch(r);
    toast(`Готово: ${r.summary.analyzed} отзывов за ${(r.summary.elapsed_ms / 1000).toFixed(1)} с`, "ok");
  } catch (e) {
    toast(e.message, "error");
  } finally {
    setLoading(btn, false);
    $("#batchProgress").classList.add("hidden");
  }
}

function renderBatch(r) {
  const s = r.summary;
  $("#batchResults").classList.remove("hidden");
  countUp($("#kTotal"), s.analyzed);
  $("#kTotalSub").textContent = `колонка «${s.text_column}»${s.skipped_empty ? ` · пропущено пустых: ${s.skipped_empty}` : ""}`;
  countUp($("#kPos"), s.positive_share, { suffix: "%", decimals: 1 });
  $("#kPosSub").textContent = `${s.positive} отзывов`;
  countUp($("#kNeg"), s.negative_share, { suffix: "%", decimals: 1 });
  $("#kNegSub").textContent = `${s.negative} отзывов${s.neutral ? ` · спорных ${s.neutral}` : ""}`;
  countUp($("#kIdx"), s.satisfaction_index, { decimals: 1 });
  $("#kIdx").title = "Индекс удовлетворённости/доверия = средняя P(позитив) × 100";
  setTimeout(() => ($("#kIdxBar").style.width = s.satisfaction_index + "%"), 50);

  drawBatchCharts(s);
  renderFlags(r.red_flags);
  $("#dlCsv").href = API_BASE + r.download.csv;
  $("#dlJson").href = API_BASE + r.download.json;
  state.filter = "all"; state.query = ""; $("#search").value = "";
  $$("#filterSeg button").forEach((b) => b.classList.toggle("is-active", b.dataset.f === "all"));
  renderTable(true);
  $("#batchResults").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderFlags(flags) {
  const box = $("#flags");
  if (!flags.length) {
    box.innerHTML = `<div class="empty"><div class="mascot">🎉</div><p class="empty__title">Красных флагов нет</p><p class="muted">Модель не нашла негативных отзывов.</p></div>`;
    return;
  }
  box.innerHTML = flags.map((f, i) => {
    const tr = f.translation;
    const ru = tr ? (tr.ok ? `<p class="flag__ru">🇷🇺 ${esc(tr.text)}</p>` : `<p class="flag__ru is-error">перевод недоступен: ${esc(tr.error)}</p>`) : "";
    return `<div class="flag" style="animation-delay:${i * 0.04}s">
      <div class="flag__rank">#${i + 1}</div>
      <div><p class="flag__zh">${esc(f.text)}</p>${ru}</div>
      <div class="flag__side"><span class="flag__p">${pct(f.p_negative, 1)}</span><span class="flag__row">строка ${f.row}</span></div>
    </div>`;
  }).join("");
}

function filteredRecords() {
  const q = state.query.toLowerCase();
  return state.batch.records.filter((r) =>
    (state.filter === "all" || r.sentiment === state.filter) &&
    (!q || r.text.toLowerCase().includes(q) || (r.translation || "").toLowerCase().includes(q)));
}

function renderTable(reset = false) {
  if (!state.batch) return;
  const rows = filteredRecords();
  if (reset) { state.shown = 0; $("#tbody").innerHTML = ""; }
  const chunk = rows.slice(state.shown, state.shown + 50);
  $("#tbody").insertAdjacentHTML("beforeend", chunk.map((r) => `
    <tr>
      <td>${r.row}</td>
      <td>${esc(r.text)}${r.translation ? `<span class="tr-sub">🇷🇺 ${esc(r.translation)}</span>` : ""}</td>
      <td><span class="badge badge--sm badge--${r.sentiment}">${SENT[r.sentiment]?.ru || r.sentiment}</span></td>
      <td>${r.p_negative == null ? "—" : `<div class="pbar"><div class="pbar__t"><div class="pbar__f" style="width:${r.p_negative * 100}%"></div></div>${pct(r.p_negative)}</div>`}</td>
    </tr>`).join(""));
  state.shown += chunk.length;
  if (!rows.length) $("#tbody").innerHTML = `<tr><td colspan="4" class="muted" style="text-align:center;padding:24px">Ничего не найдено</td></tr>`;
  $("#btnMore").classList.toggle("hidden", state.shown >= rows.length);
}

/* ---------------- charts ---------------- */
const hasChart = () => typeof window.Chart !== "undefined";

function chartDefaults() {
  if (!hasChart() || chartDefaults.done) return;
  Chart.defaults.font.family = "Nunito, system-ui, sans-serif";
  Chart.defaults.font.weight = 700;
  Chart.defaults.color = "#8F7884";
  Chart.defaults.plugins.tooltip.backgroundColor = "#2B1A23";
  Chart.defaults.plugins.tooltip.cornerRadius = 10;
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  chartDefaults.done = true;
}

function makeChart(id, cfg) {
  state.charts[id]?.destroy();
  state.charts[id] = new Chart(document.getElementById(id), cfg);
}

function drawBatchCharts(s) {
  const parts = [
    ["Позитив", s.positive, "#3DBE8B"],
    ["Негатив", s.negative, "#FF5A6E"],
    ["Спорные", s.neutral, "#C3B6F7"],
  ].filter((p) => p[1] > 0);

  if (!hasChart()) {
    document.body.classList.add("no-chartjs");
    let acc = 0; const total = parts.reduce((a, p) => a + p[1], 0) || 1;
    const stops = parts.map(([, v, c]) => { const a = acc; acc += (v / total) * 360; return `${c} ${a}deg ${acc}deg`; }).join(",");
    $("#donutFallback").innerHTML = `<div class="donut-fb" style="background:conic-gradient(${stops})"></div>
      <div class="legend-fb">${parts.map(([n, v, c]) => `<span><i style="background:${c}"></i>${n}: ${v}</span>`).join("")}</div>`;
    const max = Math.max(...s.neg_prob_histogram.counts, 1);
    $("#histFallback").innerHTML = `<div class="hist-fb">${s.neg_prob_histogram.counts.map((c, i) =>
      `<div title="${s.neg_prob_histogram.bins[i]}: ${c}" style="height:${(c / max) * 100}%"></div>`).join("")}</div>`;
    return;
  }
  chartDefaults();
  makeChart("donutChart", {
    type: "doughnut",
    data: { labels: parts.map((p) => p[0]), datasets: [{ data: parts.map((p) => p[1]), backgroundColor: parts.map((p) => p[2]), borderColor: "#fff", borderWidth: 4, hoverOffset: 10, borderRadius: 8 }] },
    options: { maintainAspectRatio: false, cutout: "66%", plugins: { legend: { position: "bottom" },
      tooltip: { callbacks: { label: (c) => ` ${c.label}: ${c.raw} (${((c.raw / s.analyzed) * 100).toFixed(1)}%)` } } } },
    plugins: [centerText(`${s.satisfaction_index}`, "индекс")],
  });
  const n = s.neg_prob_histogram.counts.length;
  makeChart("histChart", {
    type: "bar",
    data: { labels: s.neg_prob_histogram.bins, datasets: [{ label: "отзывов", data: s.neg_prob_histogram.counts, borderRadius: 8,
      backgroundColor: s.neg_prob_histogram.counts.map((_, i) => mix("#9FE5C6", "#FF5A6E", i / (n - 1))) }] },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: { x: { grid: { display: false }, title: { display: true, text: "P(негатив)" } }, y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: "#FBEAF0" } } } },
  });
}

function centerText(big, small) {
  return {
    id: "center",
    afterDraw(chart) {
      const { ctx, chartArea: a } = chart;
      const x = (a.left + a.right) / 2, y = (a.top + a.bottom) / 2;
      ctx.save(); ctx.textAlign = "center"; ctx.fillStyle = "#FF4D8D";
      ctx.font = "900 30px Nunito, sans-serif"; ctx.fillText(big, x, y + 6);
      ctx.fillStyle = "#8F7884"; ctx.font = "700 12px Nunito, sans-serif"; ctx.fillText(small, x, y + 24);
      ctx.restore();
    },
  };
}

function mix(a, b, t) {
  const h = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
  const [x, y] = [h(a), h(b)];
  return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",")})`;
}

/* ---------------- about ---------------- */
async function loadAbout() {
  if (loadAbout.done) return;
  let info;
  try { info = await api("/api/model-info"); } catch (e) { toast(e.message, "error"); return; }
  loadAbout.done = true;
  const m = info.metrics || {};
  const ds = m.dataset || {};

  const notice = $("#demoNotice");
  const notes = [];
  if (ds.is_demo) notes.push(`⚠️ Метрики бейзлайна посчитаны на <b>демо-наборе</b> (сгенерирован для запуска «из коробки»), они завышены. Для отчёта запустите <code>ml/notebooks/BERT_finetune_colab.ipynb</code> на Online Shopping 10 Cats и положите полученные <code>reports/</code> и <code>saved_model/</code> в проект.`);
  if (!m.bert) notes.push(`🧠 BERT ещё не обучена: после Colab папка <code>saved_model/</code> подхватится автоматически при перезапуске сервера.`);
  else if (info.runtime.primary !== "bert") notes.push(`🧠 Метрики BERT есть, но веса не загружены: ${esc(info.runtime.errors?.bert || "")}`);
  notice.classList.toggle("hidden", !notes.length);
  notice.innerHTML = notes.join("<br>");

  const keys = [["accuracy", "Accuracy"], ["precision", "Precision"], ["recall", "Recall"], ["macro_f1", "Macro F1"]];
  const best = m.bert && m.baseline ? (m.bert.macro_f1 >= m.baseline.macro_f1 ? "bert" : "baseline") : null;
  const card = (key, title, sub) => {
    const x = m[key];
    const body = x ? keys.map(([k, n]) => `
      <div class="metric-row"><span>${n}</span>
        <div class="prob__track"><div class="fill ${key === "baseline" ? "fill--b" : ""}" data-w="${x[k] * 100}" style="width:0"></div></div>
        <span class="prob__val">${x[k].toFixed(3)}</span></div>`).join("")
      : `<p class="na">Метрик пока нет — обучите модель в Colab: <code>ml/notebooks/BERT_finetune_colab.ipynb</code></p>`;
    const delta = key === "bert" && x && m.baseline ? `<p class="muted small">Δ Macro F1 к бейзлайну: <b style="color:var(--accent)">${x.macro_f1 >= m.baseline.macro_f1 ? "+" : ""}${((x.macro_f1 - m.baseline.macro_f1) * 100).toFixed(2)} п.п.</b></p>` : "";
    return `<div class="card model-card ${best === key ? "is-best" : ""}">
      ${best === key ? `<span class="crown">👑 лучшая</span>` : ""}
      <h3>${title}</h3><p class="sub">${sub}</p>${body}${delta}</div>`;
  };
  const bertSub = m.bert ? `${esc(m.bert.checkpoint)} · ${m.bert.epochs} эпохи · max_len ${m.bert.max_len} · lr ${m.bert.lr}` : "hfl/chinese-roberta-wwm-ext / bert-base-chinese";
  $("#modelCards").innerHTML = card("baseline", "Baseline · TF-IDF + LogReg", "символьные n-граммы char_wb (1–3), class_weight=balanced") + card("bert", "BERT fine-tuned", bertSub);
  requestAnimationFrame(() => setTimeout(() => $$("#modelCards .fill").forEach((f) => (f.style.width = f.dataset.w + "%")), 60));

  if (!hasChart()) {
    ["cmpChart", "histTrainChart"].forEach((id) => document.getElementById(id).insertAdjacentHTML("afterend",
      `<div class="chart-off">📉 Chart.js не загрузился (нет интернета).<br>Ниже — те же графики картинками.</div>`));
    $("#noHistory").classList.add("hidden");
  } else {
    chartDefaults();
    const sets = [];
    if (m.baseline) sets.push({ label: "TF-IDF + LogReg", data: keys.map(([k]) => m.baseline[k]), backgroundColor: "#FFB3C9", borderRadius: 8 });
    if (m.bert) sets.push({ label: "BERT", data: keys.map(([k]) => m.bert[k]), backgroundColor: "#FF4D8D", borderRadius: 8 });
    const lo = Math.min(...sets.flatMap((s) => s.data), 1);
    makeChart("cmpChart", {
      type: "bar", data: { labels: keys.map((k) => k[1]), datasets: sets },
      options: { maintainAspectRatio: false, plugins: { legend: { position: "bottom" } },
        scales: { y: { min: Math.max(0, Math.floor((lo - 0.05) * 20) / 20), max: 1, grid: { color: "#FBEAF0" } }, x: { grid: { display: false } } } },
    });
    const hist = m.bert?.history;
    $("#noHistory").classList.toggle("hidden", !!hist?.length);
    if (hist?.length) {
      makeChart("histTrainChart", {
        type: "line",
        data: { labels: hist.map((h) => `эп. ${h.epoch}`), datasets: [
          { label: "train_loss", data: hist.map((h) => h.train_loss), borderColor: "#FF4D8D", backgroundColor: "#FF4D8D", tension: .35, yAxisID: "y" },
          { label: "val_loss", data: hist.map((h) => h.val_loss), borderColor: "#A897F0", backgroundColor: "#A897F0", tension: .35, yAxisID: "y" },
          { label: "val_f1", data: hist.map((h) => h.val_f1), borderColor: "#3DBE8B", backgroundColor: "#3DBE8B", tension: .35, yAxisID: "y1", borderDash: [6, 4] },
        ] },
        options: { maintainAspectRatio: false, plugins: { legend: { position: "bottom" } },
          scales: { y: { title: { display: true, text: "loss" }, grid: { color: "#FBEAF0" } },
            y1: { position: "right", title: { display: true, text: "F1" }, grid: { display: false } }, x: { grid: { display: false } } } },
      });
    }
  }

  const CAP = { "baseline_confusion.png": "Baseline — матрица ошибок", "bert_confusion.png": "BERT — матрица ошибок",
    "bert_curves.png": "BERT — кривые обучения", "comparison.png": "Сравнение моделей", "class_balance.png": "Баланс классов" };
  $("#gallery").innerHTML = info.images.length ? info.images.map((img) =>
    `<figure><img src="${API_BASE}/reports/${img}?v=${Date.now()}" alt="${esc(img)}" loading="lazy" /><figcaption>${esc(CAP[img] || img)}</figcaption></figure>`).join("")
    : `<p class="muted">Картинок пока нет — они появятся в reports/ после обучения.</p>`;
  $$("#gallery img").forEach((im) => (im.onclick = () => lightbox(im.src)));

  const exSrc = m.bert?.examples ? "bert" : "baseline";
  const ex = m[exSrc]?.examples || { correct: [], errors: [] };
  $("#exModel").textContent = MODEL_NAME[exSrc];
  const exHtml = (arr, empty) => arr.length ? arr.map((e) => `<div class="ex-item"><p>${esc(e.text)}</p>
    <div class="tags">истина <span class="badge badge--sm badge--${e.true}">${SENT[e.true].ru}</span>
    → модель <span class="badge badge--sm badge--${e.pred}">${SENT[e.pred].ru}</span> · ${pct(e.confidence, 1)}</div></div>`).join("")
    : `<p class="muted">${empty}</p>`;
  $("#exGood").innerHTML = exHtml(ex.correct, "Нет данных");
  $("#exBad").innerHTML = exHtml(ex.errors, "Ошибок на тесте нет (на демо-наборе это ожидаемо 🙂)");

  if (ds.name) {
    $("#datasetInfo").innerHTML = `Датасет: <b>${esc(ds.name)}</b> · после очистки ${ds.after_dedup ?? "—"} отзывов · train ${ds.n_train} / val ${ds.n_val} / test ${ds.n_test} · сплит ${esc(ds.split)} · классы: ${ds.classes.join(", ")}`;
  }
}

function lightbox(src) {
  const lb = document.createElement("div");
  lb.className = "lightbox";
  lb.innerHTML = `<img src="${src}" alt="" />`;
  lb.onclick = () => lb.remove();
  document.body.append(lb);
}

/* ---------------- init ---------------- */
function init() {
  $$(".tab").forEach((t) => (t.onclick = () => openTab(t.dataset.tab)));
  $$("[data-tab-link]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); openTab(a.dataset.tabLink); }));
  window.addEventListener("resize", moveGlider);

  const ta = $("#reviewInput");
  ta.addEventListener("input", updateCount);
  ta.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") predict(); });
  $("#btnPredict").onclick = predict;
  $("#btnClear").onclick = () => { ta.value = ""; updateCount(); showResultState("empty"); ta.focus(); };
  $("#btnCopyTr").onclick = async () => {
    try { await navigator.clipboard.writeText($("#resTrText").textContent); toast("Перевод скопирован 📋", "ok"); } catch { /* ignore */ }
  };

  const drop = $("#drop"), input = $("#fileInput");
  input.onchange = () => onFile(input.files[0]);
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("is-over"); }));
  drop.addEventListener("drop", (e) => onFile(e.dataTransfer.files[0]));
  $("#btnBatch").onclick = runBatch;
  $("#btnSample").href = API_BASE + "/api/sample-csv";
  $("#docsLink").href = API_BASE + "/docs";

  $$("#filterSeg button").forEach((b) => (b.onclick = () => {
    $$("#filterSeg button").forEach((x) => x.classList.toggle("is-active", x === b));
    state.filter = b.dataset.f; renderTable(true);
  }));
  let tmr;
  $("#search").addEventListener("input", (e) => { clearTimeout(tmr); tmr = setTimeout(() => { state.query = e.target.value; renderTable(true); }, 200); });
  $("#btnMore").onclick = () => renderTable(false);

  const start = location.hash.replace("#", "");
  openTab(["single", "batch", "about"].includes(start) ? start : "single");
  window.addEventListener("hashchange", () => {
    const h = location.hash.replace("#", "");
    if (["single", "batch", "about"].includes(h)) openTab(h);
  });
  document.fonts?.ready.then(moveGlider);
  checkHealth();
  setInterval(checkHealth, 20000);
  loadExamples();
}

document.addEventListener("DOMContentLoaded", init);
