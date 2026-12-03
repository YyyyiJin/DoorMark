const $ = (s) => document.querySelector(s);
const showError = (sel, err) => { $(sel).textContent = err.message; $(sel).classList.remove("hidden"); };
const recordBody = (date, h, w) => ({ date, height_cm: h ? +h : null, weight_kg: w ? +w : null });
// Save a measurement; a value that jumps from the previous visit comes back as 409 and is saved only if the parent confirms.
const saveRecord = async (path, method, body) => {
  const view = state.childView;
  try {
    return await api(path, { method, body: JSON.stringify(body) });
  } catch (err) {
    if (err.status !== 409 || state.childView !== view || !window.confirm(err.message)) throw err;
    return api(path, { method, body: JSON.stringify({ ...body, confirm: true }) });
  }
};
const api = async (path, opts = {}) => {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await res.json().catch(() => ({}));
  if (res.status === 401 && !path.startsWith("/api/auth/")) { showAuth(true); throw new Error("please log in"); }
  if (!res.ok) {
    const d = body.detail;
    const err = new Error(Array.isArray(d) ? d.map((x) => x.msg).join("; ") : d || res.statusText);
    err.status = res.status;
    throw err;
  }
  return body;
};

const state = { kids: [], kid: null, childView: null, records: [], measure: "height", chart: null, chartDraw: null, llm: false };
const SEX = { male: "Boy", female: "Girl" };
const UNIT = { height: "cm", weight: "kg" };
const KEY = { height: "height_cm", weight: "weight_kg" };
// shown when /api/status says no model is available (same wording as the server's no_model_message())
const NO_MODEL = "no AI model is configured (set an API key in .env, or start Ollama)";

function fmtAge(m) {
  if (m < 24) return `${m.toFixed(1)} mo`;
  const t = Math.round(m), y = Math.floor(t / 12), mm = t - y * 12;
  return mm ? `${y} y ${mm} mo` : `${y} y`;
}
const DAYS_PER_MONTH = 30.4375;
function ageToDate(months) {   // birth date + age, as a calendar date (UTC to avoid time-zone shifts)
  const d = new Date(`${state.kid.birth_date}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + Math.round(months * DAYS_PER_MONTH));
  return d;
}
const fmtDate = (d) => d.toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric", timeZone: "UTC" });
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

// ------------------------------------------------------------ kids
async function loadKids(selectId, select = true) {
  state.kids = await api("/api/children");
  const ul = $("#kid-list");
  ul.innerHTML = "";
  for (const k of state.kids) {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><span class="sex">${SEX[k.sex]}</span>`;
    li.firstChild.textContent = k.name;
    li.onclick = () => selectKid(k.id);
    li.dataset.id = k.id;
    ul.appendChild(li);
  }
  $("#kid-empty").classList.toggle("hidden", state.kids.length > 0);
  const want = selectId ?? state.kid?.id ?? state.kids[0]?.id;
  if (!select) {   // refresh the list only, keep the open child as it is
    ul.querySelectorAll("li").forEach((li) => li.classList.toggle("active", +li.dataset.id === state.kid?.id));
    return;
  }
  if (want && state.kids.some((k) => k.id === want)) await selectKid(want);
  else showKid(false);
}

function showKid(on) {
  if (!on) {
    state.childView = null;
    resetRecordForm();
    clearForecasts(true);
    clearChart();
  }
  $("#kid-detail").classList.toggle("hidden", !on);
  $("#no-kid").classList.toggle("hidden", on);
}

async function selectKid(id) {
  if (state.kid?.id !== id) resetRecordForm();
  const view = {};
  state.childView = view;
  state.kid = state.kids.find((k) => k.id === id);
  state.records = [];
  clearForecasts(true);
  clearChart();
  closeEditKid();
  document.querySelectorAll("#kid-list li").forEach((li) => li.classList.toggle("active", +li.dataset.id === id));
  renderKidHead();
  renderRecords();
  showKid(true);
  const add = $("#rec-form button[type=submit]");
  add.disabled = true;
  try {
    const records = await api(`/api/children/${id}/records`);
    if (state.childView !== view) return;
    state.records = records;
    renderRecords();
  } catch (err) {
    if (state.childView === view) showError("#rec-error", err);
    return;
  } finally {
    if (state.childView === view) add.disabled = false;
  }
  await renderChart();
  if (state.childView === view) refreshForecasts();
}

function renderKidHead() {
  $("#kid-name").textContent = state.kid.name;
  $("#kid-meta").textContent = `${SEX[state.kid.sex]} · born ${state.kid.birth_date}`;
}

$("#kid-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target));
  try {
    const k = await api("/api/children", { method: "POST", body: JSON.stringify(f) });
    e.target.reset();
    $("#add-kid").open = false;
    await loadKids(k.id);
  } catch (err) { alert(err.message); }
};

function closeEditKid() { $("#edit-kid-form").classList.add("hidden"); }
$("#edit-kid").onclick = () => {
  const f = $("#edit-kid-form");
  f.name.value = state.kid.name; f.sex.value = state.kid.sex; f.birth_date.value = state.kid.birth_date;
  $("#edit-kid-error").classList.add("hidden");
  f.classList.toggle("hidden");
};
$("#edit-kid-cancel").onclick = closeEditKid;
$("#edit-kid-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target));
  try {
    const k = await api(`/api/children/${state.kid.id}`, { method: "PUT", body: JSON.stringify(f) });
    closeEditKid();
    await loadKids(k.id);
  } catch (err) { showError("#edit-kid-error", err); }
};

$("#del-kid").onclick = async () => {
  if (!confirm(`Delete ${state.kid.name} and all measurements?`)) return;
  try {
    await api(`/api/children/${state.kid.id}`, { method: "DELETE" });
    state.kid = null;
    await loadKids();
  } catch (err) { alert(err.message); }
};

$("#demo-btn").onclick = async () => {
  try {
    const r = await api("/api/demo", { method: "POST" });
    await loadKids(r.created[0]);
  } catch (err) { alert(err.message); }
};

// ------------------------------------------------------------ records
function resetRecordForm() {
  $("#rec-form").reset();
  $("#rec-error").classList.add("hidden");
}

function renderRecords() {
  const tb = $("#rec-body");
  tb.innerHTML = "";
  for (const r of [...state.records].reverse()) {
    const tr = document.createElement("tr");
    const p = (v) => (v == null ? "–" : `P${v.toFixed(0)}`);
    tr.innerHTML = `<td>${r.date}</td><td>${fmtAge(r.age_months)}</td>
      <td class="num">${r.height_cm ?? "–"}</td><td class="num">${p(r.height_percentile)}</td>
      <td class="num">${r.weight_kg ?? "–"}</td><td class="num">${p(r.weight_percentile)}</td>
      <td><span class="rec-actions"><button title="Edit" class="rec-edit">✎</button><button title="Delete" class="rec-del">✕</button></span></td>`;
    tr.querySelector(".rec-del").onclick = async () => {
      if (!confirm(`Delete the measurement of ${r.date}?`)) return;
      const view = state.childView, id = state.kid.id;
      try {
        await api(`/api/records/${r.id}`, { method: "DELETE" });
        if (state.childView !== view) return;
        const records = await api(`/api/children/${id}/records`);
        if (state.childView === view) recordsChanged(records);
      } catch (err) {
        if (state.childView === view) showError("#rec-error", err);
      }
    };
    tr.querySelector(".rec-edit").onclick = () => editRecordRow(tr, r);
    tb.appendChild(tr);
  }
}

function recordsChanged(records) {
  state.records = records;
  clearForecasts();
  renderRecords(); renderChart();
  refreshForecasts();
}

function editRecordRow(tr, r) {
  tr.innerHTML = `<td><input type="date" name="date" required></td><td></td>
    <td><input type="number" name="height_cm" step="0.1" min="30" max="230"></td><td></td>
    <td><input type="number" name="weight_kg" step="0.01" min="0.5" max="250"></td><td></td>
    <td><span class="rec-actions"><button title="Save" class="rec-save">✓</button><button title="Cancel" class="rec-cancel">↺</button></span></td>`;
  const q = (n) => tr.querySelector(`[name=${n}]`);
  q("date").value = r.date; q("height_cm").value = r.height_cm ?? ""; q("weight_kg").value = r.weight_kg ?? "";
  tr.querySelector(".rec-cancel").onclick = renderRecords;
  tr.querySelector(".rec-save").onclick = async () => {
    const view = state.childView;
    const body = recordBody(q("date").value, q("height_cm").value, q("weight_kg").value);
    $("#rec-error").classList.add("hidden");
    try {
      const records = await saveRecord(`/api/records/${r.id}`, "PUT", body);
      if (state.childView === view) recordsChanged(records);
    } catch (err) {
      if (state.childView === view) showError("#rec-error", err);
    }
  };
}

$("#rec-form").onsubmit = async (e) => {
  e.preventDefault();
  const view = state.childView;
  const f = Object.fromEntries(new FormData(e.target));
  const body = recordBody(f.date, f.height_cm, f.weight_kg);
  $("#rec-error").classList.add("hidden");
  try {
    const records = await saveRecord(`/api/children/${state.kid.id}/records`, "POST", body);
    if (state.childView !== view) return;
    e.target.reset();
    recordsChanged(records);
  } catch (err) {
    if (state.childView === view) showError("#rec-error", err);
  }
};

// ------------------------------------------------------------ chart
document.querySelectorAll("#measure-seg button").forEach((b) => {
  b.onclick = () => {
    state.measure = b.dataset.m;
    document.querySelectorAll("#measure-seg button").forEach((x) => x.classList.toggle("on", x === b));
    renderChart();
  };
});

function clearChart() {
  state.chart?.destroy();
  state.chart = null;
}

async function renderChart() {
  const view = state.childView;
  if (!view) return;
  const draw = {};
  state.chartDraw = draw;
  const m = state.measure, key = KEY[m];
  const pts = state.records.filter((r) => r[key] != null).map((r) => ({ x: r.age_months / 12, y: r[key] }));
  const lastAge = state.records.length ? state.records[state.records.length - 1].age_months : 24;
  const firstAge = state.records.length ? state.records[0].age_months : 0;
  const start = Math.max(0, firstAge - 3), end = Math.min(240, lastAge + 15);
  const ref = await api(`/api/reference?sex=${state.kid.sex}&measure=${m}&start=${start}&end=${end}`);
  if (state.childView !== view || state.chartDraw !== draw) return;
  const line = (c) => ref.points.map((p) => ({ x: p.age_months / 12, y: p[c] }));

  const ds = [
    { label: "P97", data: line("p97"), borderWidth: 0, pointRadius: 0, fill: "+1", backgroundColor: css("--band") },
    { label: "P3", data: line("p3"), borderWidth: 0, pointRadius: 0, fill: false },
    { label: "P50", data: line("p50"), borderColor: css("--mid"), borderDash: [4, 4], borderWidth: 1, pointRadius: 0 },
    { label: "Measured", data: pts, borderColor: css("--accent"), backgroundColor: css("--accent"), borderWidth: 2.5, pointRadius: 3.5 },
  ];
  const forecastLabels = [];
  if (pts.length) {
    for (const meth of METHODS) {
      const f = state.forecasts[meth.id];
      if (f?.status !== "ok") continue;
      const fp = f.result.predictions.map((p) => ({ x: p.target_age_months / 12, y: p[key] })).filter((p) => p.y != null);
      const rg = meth.rec ? (f.result.ranges || []).filter((r) => r[key]) : [];
      if (rg.length) {   // shaded "likely" band: upper edge filled down to the lower edge (the next dataset)
        const edge = (j) => [pts[pts.length - 1], ...rg.map((r) => ({ x: r.target_age_months / 12, y: r[key][j] }))];
        ds.push({ label: RANGE, data: edge(1), borderWidth: 0, pointRadius: 0, fill: "+1", backgroundColor: RANGE_FILL });
        ds.push({ label: RANGE_LOW, data: edge(0), borderWidth: 0, pointRadius: 0, fill: false });
        forecastLabels.push(RANGE);
      }
      forecastLabels.push(meth.label);
      ds.push({ label: meth.label, data: [pts[pts.length - 1], ...fp], borderColor: meth.color, backgroundColor: meth.color,
        borderDash: [6, 5], borderWidth: 2.5, pointRadius: (c) => (c.dataIndex === 0 ? 0 : 5) });
    }
  }
  ds.forEach((d) => { d.hidden = state.hidden.has(d.label) || (["P97", "P3"].includes(d.label) && state.hidden.has("P50")) ||
                                 (d.label === RANGE_LOW && state.hidden.has(RANGE)); });
  const shown = ["Measured", "P50", ...forecastLabels];
  const opts = {
    responsive: true, maintainAspectRatio: false, animation: false, parsing: false,
    interaction: { mode: "nearest", intersect: false },
    scales: {
      x: { type: "linear", title: { display: true, text: "Age (years)", color: css("--muted") },
           ticks: { color: css("--muted") }, grid: { color: css("--line") } },
      y: { title: { display: true, text: `${m === "height" ? "Height" : "Weight"} (${UNIT[m]})`, color: css("--muted") },
           ticks: { color: css("--muted") }, grid: { color: css("--line") } },
    },
    plugins: {
      legend: { position: "top", align: "end",
        labels: { color: css("--ink"), usePointStyle: true, pointStyle: "line", boxWidth: 28, padding: 14,
                  filter: (i) => shown.includes(i.text),
                  // forecast lines first, measured data and the median at the right end
                  sort: (a, b) => (["Measured", "P50"].includes(a.text) - ["Measured", "P50"].includes(b.text)) ||
                                  (a.text === "P50") - (b.text === "P50") || a.datasetIndex - b.datasetIndex },
        onClick: (e, item, legend) => {   // toggle a line, and remember it when the chart is redrawn
          const d = legend.chart.data.datasets[item.datasetIndex];
          d.hidden = !d.hidden;
          if (d.hidden) state.hidden.add(d.label); else state.hidden.delete(d.label);
          if (d.label === "P50") {   // the shaded band goes with the median line
            legend.chart.data.datasets.slice(0, 2).forEach((b) => { b.hidden = d.hidden; });
          }
          if (d.label === RANGE) legend.chart.data.datasets.filter((b) => b.label === RANGE_LOW).forEach((b) => { b.hidden = d.hidden; });
          legend.chart.update();
        } },
      tooltip: { filter: (i) => !["P97", "P3", "P50", RANGE, RANGE_LOW].includes(i.dataset.label),
        callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(1)} ${UNIT[m]} (${fmtAge(c.parsed.x * 12)})` } },
    },
  };
  clearChart();
  state.chart = new Chart($("#chart"), { type: "line", data: { datasets: ds }, options: opts });
}

// ------------------------------------------------------------ forecast
// "rec" is the default: the method results/recommendation.json names, with its measured error range. The research
// view adds the other methods (baselines and the AI tiers evaluated in the study) as extra lines.
const METHODS = [
  { id: "rec", label: "Recommended forecast", body: { method: "recommended" }, color: "#d9822b", rec: true },
  { id: "keep_z", label: "Keep percentile", body: { method: "keep_z", tier: 0 }, color: "#8c8c8c", research: true },
  { id: "ridge_z", label: "Ridge on percentile trend", body: { method: "ridge_z", tier: 0 }, color: "#2e8b57", research: true },
  { id: "agent0", label: "AI agent: no tools", body: { method: "agent", tier: 0 }, color: "#3b82c4", agent: true, research: true },
  { id: "agent1", label: "AI agent: tier 1 tools", body: { method: "agent", tier: 1 }, color: "#8b5cc7", agent: true, research: true },
  { id: "agent2", label: "AI agent: tier 2 tools", body: { method: "agent", tier: 2 }, color: "#b5651d", agent: true, research: true },
  { id: "agent3", label: "AI agent: tier 3 tools", body: { method: "agent", tier: 3 }, color: "#c2417a", agent: true, research: true },
];
const RANGE = "Likely range", RANGE_LOW = "Likely range (low)", RANGE_FILL = "rgba(217, 130, 43, 0.35)";
const SHORT_NAME = { keep_z: "keep percentile", ridge_z: "percentile trend model", agent_tier0: "AI, no tools",
  agent_tier1: "AI, tier 1", agent_tier2: "AI, tier 2", agent_tier3: "AI, tier 3" };
state.forecasts = {};              // method id -> {status: "working" | "ok" | "failed", result?, error?, start}
state.hidden = new Set();          // legend items the user switched off
state.selected = new Set(["rec"]); // methods shown: the recommendation always, others from the research view
state.research = (() => { try { return localStorage.getItem("tt-research") === "1"; } catch { return false; } })();

function clearForecasts(resetSelection = false) {
  state.forecasts = {};
  if (resetSelection) state.selected = new Set(["rec"]);
  syncPicker();
  $("#forecast-box").classList.add("hidden");
}

async function runMethod(m) {
  if (!state.kid || !state.records.length) return;
  const token = {}, kidId = state.kid.id;
  state.forecasts[m.id] = { status: "working", start: Date.now(), token };
  renderForecast();
  let entry;
  try {
    const r = await api(`/api/children/${kidId}/forecast`, { method: "POST", body: JSON.stringify(m.body) });
    // a research method that cannot run (an agent without a model, ridge_z without saved weights) comes back as the
    // baseline with a notice: show the reason, don't plot the baseline under its name
    entry = m.research && m.id !== "keep_z" && r.method === "keep_z" ? { status: "failed", error: r.notice } : { status: "ok", result: r };
  } catch (err) { entry = { status: "failed", error: err.message }; }
  if (state.forecasts[m.id]?.token !== token) return;   // unticked, child changed, or re-run since
  state.forecasts[m.id] = entry;
  renderForecast(); renderChart();
}

function refreshForecasts() {   // (re)compute every selected method, e.g. after measurements change
  METHODS.filter((m) => state.selected.has(m.id)).forEach(runMethod);
}

// dropdown with one checkbox per AI version; ticking runs it and adds its line, unticking removes it
function buildPicker() {
  const menu = $("#model-menu");
  menu.innerHTML = METHODS.filter((m) => m.research).map((m) => `
    <label class="pick"><input type="checkbox" value="${m.id}"><span class="dot" style="background:${m.color}"></span><span class="pick-label">${m.label}</span><span class="pick-status" data-s="${m.id}"></span></label>`).join("") +
    `<p class="tools pick-note">${state.llm ? "Each AI version takes from 10 s to a few minutes." : "AI versions need a model: set an API key in .env, or start Ollama."}</p>`;
  menu.querySelectorAll("input").forEach((box) => {
    box.disabled = !state.llm && METHODS.find((x) => x.id === box.value).agent;
    box.onchange = () => {
      const m = METHODS.find((x) => x.id === box.value);
      if (box.checked) {
        state.selected.add(m.id);
        state.hidden.delete(m.label);
        runMethod(m);
      } else {
        state.selected.delete(m.id);
        delete state.forecasts[m.id];
        renderForecast(); renderChart();
      }
      syncPicker();
    };
  });
  syncPicker();
  const tog = $("#research-toggle");
  tog.checked = state.research;
  tog.onchange = () => {
    state.research = tog.checked;
    try { localStorage.setItem("tt-research", state.research ? "1" : "0"); } catch { /* private mode: not remembered */ }
    if (!state.research) {   // leaving the research view removes its lines
      METHODS.filter((m) => m.research).forEach((m) => { state.selected.delete(m.id); delete state.forecasts[m.id]; });
      renderForecast(); renderChart();
    }
    syncPicker();
  };
}
function syncPicker() {
  $("#model-pick").classList.toggle("hidden", !state.research);
  document.querySelectorAll("#model-menu input").forEach((b) => { b.checked = state.selected.has(b.value); });
  syncStatus();
}
// Progress next to each ticked method in the dropdown and in a line above the chart, so a running or failed
// forecast is visible without scrolling down to the forecast cards.
function syncStatus() {
  const txt = (f) => !f ? "" : f.status === "working" ? "working…" : f.status === "failed" ? "failed" : "✓";
  document.querySelectorAll("#model-menu .pick-status").forEach((el) => {
    const f = state.forecasts[el.dataset.s];
    el.className = `pick-status ${f?.status ?? ""}`;
    el.innerHTML = f?.status === "working" ? `working… <span class="elapsed" data-id="${el.dataset.s}"></span>` : txt(f);
  });
  const n = METHODS.filter((m) => m.research && state.selected.has(m.id)).length;
  const running = METHODS.some((m) => m.agent && state.forecasts[m.id]?.status === "working");
  $("#model-pick summary").textContent = (n ? `Compare methods (${n})` : "Compare methods") + (running ? " · working…" : "");
  const line = $("#fc-status");
  const busy = METHODS.filter((m) => state.forecasts[m.id]?.status === "working" && m.agent);
  const failed = METHODS.filter((m) => state.forecasts[m.id]?.status === "failed");
  const parts = busy.map((m) => `<span><span class="dot" style="background:${m.color}"></span>${m.label}: working… <span class="elapsed" data-id="${m.id}"></span></span>`)
    .concat(failed.map((m) => `<span class="failed"><span class="dot" style="background:${m.color}"></span>${m.label}: failed, see the reason under Forecast</span>`));
  line.innerHTML = parts.join("");
  line.classList.toggle("hidden", !parts.length);
  tickElapsed();
}
document.addEventListener("click", (e) => {   // close the dropdown when clicking elsewhere
  const d = $("#model-pick");
  if (d.open && !d.contains(e.target)) d.open = false;
});
function tickElapsed() {   // elapsed time next to each version still working, so a slow model does not look frozen
  document.querySelectorAll(".elapsed").forEach((el) => {
    const f = state.forecasts[el.dataset.id];
    if (f?.start) el.textContent = `${Math.round((Date.now() - f.start) / 1000)} s`;
  });
}
setInterval(tickElapsed, 1000);

const CAT = { short: "short (<P3)", normal: "normal", tall: "tall (>P97)", underweight: "underweight", healthy: "healthy",
  overweight: "overweight", obese: "obese", unknown: "–" };

function renderForecast() {
  syncStatus();
  const box = $("#forecast-box");
  const rows = METHODS.filter((m) => state.forecasts[m.id]);
  if (!rows.length) { box.classList.add("hidden"); return; }
  const lastAge = state.records[state.records.length - 1].age_months;
  const cell = (m, i) => {
    const f = state.forecasts[m.id];
    if (f.status === "working") return `<td colspan="2" class="muted">${m.agent ? "AI working…" : "calculating…"} <span class="elapsed" data-id="${m.id}"></span></td>`;
    if (f.status === "failed") return `<td colspan="2" class="muted">no forecast</td>`;
    const p = f.result.predictions[i];   // ranges are on the single-method card and the chart, not in this table
    return `<td class="num"><b style="color:${m.color}">${p.height_cm?.toFixed(1) ?? "–"}</b> cm</td>
            <td class="num"><b style="color:${m.color}">${p.weight_kg?.toFixed(1) ?? "–"}</b> kg</td>`;
  };
  const name = (m) => {
    const r = state.forecasts[m.id].result;
    return m.rec && r ? `Recommended<span class="rng">${SHORT_NAME[r.method] ?? r.method}</span>` : m.label;
  };
  const solo = rows.length === 1 && rows[0].rec && state.forecasts.rec.status === "ok";   // the parent's default view
  const soloBody = (i) => {
    const r = state.forecasts.rec.result, p = r.predictions[i], rr = r.ranges?.[i];
    const one = (k, u, lab) => `<div class="one"><span class="one-lab">${lab}</span><b>${p[k]?.toFixed(1) ?? "–"}</b> ${u}${
      rr?.[k] ? `<span class="rng">likely ${rr[k][0].toFixed(1)}–${rr[k][1].toFixed(1)} ${u}</span>` : ""}</div>`;
    return `<div class="one-grid">${one("height_cm", "cm", "Height")}${one("weight_kg", "kg", "Weight")}</div>
      <div class="pred-method">Recommended · ${SHORT_NAME[r.method] ?? r.method}</div>`;
  };
  const card = (i) => {
    const age = lastAge + (i ? 12 : 6);
    return `<div class="pred-card"><div class="pred-when">In ${i ? 12 : 6} months</div>
      <div class="pred-date">${fmtDate(ageToDate(age))} <span>· age ${fmtAge(age)}</span></div>
      ${solo ? soloBody(i) + "</div>" : ""}${solo ? "" : `<table class="pred-table"><tbody>${rows.map((m) => `<tr><td><span class="dot" style="background:${m.color}"></span>${name(m)}</td>${cell(m, i)}</tr>`).join("")}</tbody></table></div>`}`;
  };
  const details = rows.filter((m) => {
    const f = state.forecasts[m.id];
    return f.status === "failed" || (f.status === "ok" && (m.agent || f.result.notice));
  })
    .map((m) => {
      const f = state.forecasts[m.id], r = f.result;
      if (f.status === "failed") return `<details open><summary><span class="dot" style="background:${m.color}"></span>${m.label}: failed</summary><p class="notice" data-t="${m.id}"></p></details>`;
      const tools = r.tool_calls?.length ? `${r.tool_calls.length} tool calls (${[...new Set(r.tool_calls.map((t) => t.name))].join(", ")})` : "no tool calls";
      const cats = r.predictions.map((p, i) => `${i ? "12" : "6"} mo: height ${CAT[p.height_category] ?? "–"}, BMI ${CAT[p.bmi_category] ?? "–"}`).join(" · ");
      const pv = r.provenance;
      const model = pv ? `Model: ${pv.served_model || pv.model}${pv.digest ? ` (ID ${pv.digest})` : ""} on ${pv.provider}, thinking ${pv.thinking} · ` : "";
      const flags = checkNotes(r);
      return `<details${flags ? " open" : ""}><summary><span class="dot" style="background:${m.color}"></span>${name(m)}: ${m.agent ? "reasoning" : "note"}${flags ? " · checked by code" : ""}</summary>
        ${flags}<p class="expl" data-t="${m.id}"></p><p class="tools">${cats}</p>
        <p class="tools">${m.agent ? `${model}${tools}` : ""}</p></details>`;
    }).join("");
  const rec = state.forecasts.rec?.status === "ok" ? state.forecasts.rec.result : null;
  const ev = rec?.range_evidence;
  const recInfo = !rec ? "" : `<p class="summary" data-sum="1"></p>
    <p class="tools">${rec.ranges ? `<b>Likely range:</b> the middle ${rec.coverage ? rec.coverage[1] - rec.coverage[0] : 80}% of the errors this method made on comparable forecasts in the study (up to ${ev?.n ?? "?"} forecasts from ${ev?.children ?? "?"} children). The study children were born around 1928–29 in one city, so the range describes past errors, not a guarantee.` : "<b>No range shown:</b> <span data-note=\"1\"></span>."}
    ${rec.ranges && rec.range_note ? ` Note: <span data-note="1"></span>.` : ""}
    <button class="link" id="how-accurate">How accurate is this?</button></p>`;
  box.innerHTML = `<h2>Forecast</h2>
    <div class="pred-cards">${card(0)}${card(1)}</div>
    ${recInfo}
    ${rows.some((m) => m.agent && state.forecasts[m.id].status === "working") ? `<p class="tools">The recommended forecast is instant. The AI versions each need several model calls${
      state.provider === "gemini" ? "; a free Gemini key allows only a few calls per minute, so they can take a minute or two" :
      state.provider === "ollama" ? "; a local model answers one call at a time, so they can take a few minutes" : ""}.</p>` : ""}
    ${state.llm || !rows.some((m) => m.agent) ? "" : `<p class="notice">AI versions cannot run: ${NO_MODEL}.</p>`}
    ${details}
    <p class="tools">Click a name in the chart legend to hide or show its line. Forecasts are for information only and do not replace a doctor's assessment.</p>`;
  box.querySelectorAll("[data-sum]").forEach((el) => { el.textContent = rec.summary || ""; });   // contains the child's name
  box.querySelectorAll("[data-note]").forEach((el) => { el.textContent = rec.range_note || ""; });
  const how = $("#how-accurate");
  if (how) how.onclick = () => document.querySelector('.tab[data-view="accuracy"]').click();
  box.querySelectorAll("[data-t]").forEach((el) => {   // model text goes in as text, never as HTML
    const f = state.forecasts[el.dataset.t];
    if (f.status === "failed") el.textContent = f.error;
    else markClaims(el, f.result.explanation || "(no explanation given)", f.result.explanation_check?.unsupported || []);
  });
  box.classList.remove("hidden");
}

// What code changed or doubted in an AI answer (backend/agents/output_checks.py): numbers only, no model text.
function checkNotes(r) {
  const notes = [];
  const bad = r.explanation_check?.unsupported?.length || 0;
  if (bad) notes.push(`<p class="notice">Code check: ${bad} percentile${bad > 1 ? "s" : ""} in this explanation ${bad > 1 ? "do" : "does"} not match the growth chart (marked below). The forecast numbers above are checked separately; do not rely on the marked parts.</p>`);
  const ch = r.move_limit?.changes || [];
  if (ch.length) {
    const unit = (c) => c.measure === "height" ? "cm" : "kg";
    const list = ch.map((c) => `${Math.round(c.target_age_months - state.records[state.records.length - 1].age_months)} mo ${c.measure} ${
      c.original.toFixed(1)} → ${c.capped.toFixed(1)} ${unit(c)}`).join(", ");
    notes.push(`<p class="notice">Limited: the AI moved this child far off their usual percentile line. In our study such big moves were mostly too big, so the app pulled ${
      ch.length > 1 ? "these values" : "this value"} back to ${r.move_limit.limit_z} SD from the line: ${list}. The explanation below still describes the AI's original numbers.</p>`);
  }
  return notes.join("");
}
// Put the model's text into el as text nodes, wrapping each unsupported claim in <mark> (never as HTML).
function markClaims(el, text, bad) {
  el.textContent = "";
  let rest = text;
  while (rest) {
    const hits = bad.map((b) => [rest.indexOf(b), b]).filter(([i]) => i >= 0).sort((a, b) => a[0] - b[0]);
    if (!hits.length) { el.append(rest); break; }
    const [i, b] = hits[0];
    const end = i + b.length + (rest[i + b.length] === ")" ? 1 : 0);   // the claim's closing bracket too
    el.append(rest.slice(0, i));
    const mk = document.createElement("mark");
    mk.className = "claim-bad"; mk.title = "Does not match the growth chart"; mk.textContent = rest.slice(i, end);
    el.append(mk);
    rest = rest.slice(end);
  }
}

// ------------------------------------------------------------ accuracy view
const METHOD_NAME = { keep_z: "Keep percentile (baseline)", keep_z_mean3: "Mean percentile of last 3", z_trend: "Percentile trend",
  ridge_z: "Ridge on percentile trend",
  agent_tier0: "Agent · no tools", agent_tier1: "Agent · tier 1", agent_tier2: "Agent · tier 2", agent_tier3: "Agent · tier 3" };

// The recommended method, why it was chosen and its measured error ranges (results/recommendation.json).
const BAND_NAME = (b) => b[0] === 0 ? "under 2 years" : b[1] >= 240 ? `${b[0] / 12} years and over` : `${b[0] / 12}–${b[1] / 12} years`;
async function renderRecommendation() {
  const el = $("#acc-rec");
  const r = await api("/api/recommendation").catch(() => ({ available: false }));
  if (!r.available) { el.innerHTML = ""; return; }
  const maeText = (o) => Object.entries(o || {}).map(([m, v]) => `${METHOD_NAME[m] ?? m} ${v.toFixed(2)} cm`).join(", ");
  const mae = maeText(r.selection?.dev_height_mae_filled);
  const devByBand = Object.fromEntries((r.selection?.by_band || []).map((c) => [c.ages_months.join("-"), c]));
  const methods = [...new Set((r.bands || []).map((b) => b.method))];
  const title = r.by_age && methods.length > 1 ? "chosen for each age"
    : (METHOD_NAME[methods[0] ?? r.method] ?? methods[0] ?? r.method);
  const rng = (g, u) => !g ? `<span class="muted">none in the study</span>` : g.p10 == null ? `<span class="muted">too few (${g.n})</span>`
    : `${g.p10 >= 0 ? "+" : ""}${g.p10.toFixed(1)} to ${g.p90 >= 0 ? "+" : ""}${g.p90.toFixed(1)} ${u}<br><span class="muted">${g.n} forecasts, ${g.children} children</span>`;
  let html = `<h2 style="margin-top:16px">The forecast card's method: ${title}</h2>
    <p>Chosen on the dev children by a rule fixed before the test run: the lowest height error (failed forecasts counted
    as keep-percentile), and a difference under ${r.selection?.tie_cm ?? 0.05} cm counts as a tie, won by the simpler
    method. ${r.by_age ? `The rule is applied within each age band (since Dec 3, after the test results showed the
    ridge model ahead from 9 years; over all ages it picks keep-percentile, dev height error: ${mae}).`
    : `Dev height error: ${mae}.`}</p>
    <p>The card's "likely" range is the middle ${r.coverage ? r.coverage[1] - r.coverage[0] : 80}% of this method's real
    errors (truth minus forecast) on the ${r.test_children ?? ""} test children, added to the forecast. A group needs at
    least ${r.min_values} values from ${r.min_children} children; otherwise the card shows no range.</p>
    <div class="table-wrap"><table><thead><tr><th>Age at last visit</th><th>Method</th><th>Height, 6 months</th><th>Height, 12 months</th>
    <th>Weight, 6 months</th><th>Weight, 12 months</th></tr></thead><tbody>`;
  for (const b of r.bands || []) {
    const dev = devByBand[b.ages_months.join("-")];
    html += `<tr><td>${BAND_NAME(b.ages_months)}</td><td>${METHOD_NAME[b.method] ?? b.method}${dev
      ? `<br><span class="muted">dev: ${maeText(dev.dev_height_mae_filled)}</span>` : ""}</td><td class="num">${rng(b.range.height["6"], "cm")}</td>
      <td class="num">${rng(b.range.height["12"], "cm")}</td><td class="num">${rng(b.range.weight["6"], "kg")}</td>
      <td class="num">${rng(b.range.weight["12"], "kg")}</td></tr>`;
  }
  el.innerHTML = html + `</tbody></table></div><h2 style="margin-top:20px">Every method compared</h2>`;
}

async function renderAccuracy() {
  const el = $("#acc-content");
  renderRecommendation();
  const d = await api("/api/accuracy");
  if (!d.available) { el.innerHTML = `<p class="muted">No results yet. Run scripts/paper_results.py --app-summary results/latest_summary.json.</p>`; return; }
  const rows = d.summary;
  // colour by the paired comparison against keep_z (child-bootstrap CI of the error difference)
  const verdict = Object.fromEntries((d.paired || []).filter((p) => p.b === "keep_z")
    .map((p) => [`${p.a}|${p.measure}|${p.horizon_m}`, p.verdict]));
  const cell = (r) => {
    const v = verdict[`${r.method}|${r.measure}|${r.horizon_m}`];
    const cls = v === "a better" ? "better" : v === "b better" ? "worse" : "";
    return `<td class="num ${cls}">${r.MAE.toFixed(2)} <span class="muted">[${r.MAE_CI_low.toFixed(2)}, ${r.MAE_CI_high.toFixed(2)}]</span></td>`;
  };
  let html = `<p>${d.split === "test" ? "Held-out test" : "Dev"} children: ${d.n_children} · ${d.n_tasks} forecasts per method
    ${d.model ? `· AI model ${d.model}, ${d.reps} run per task` : "· baselines only so far: the AI agent rows are added when the test run is finished"}</p>`;
  for (const m of ["height", "weight"]) {
    html += `<h2 style="margin-top:16px">${m === "height" ? "Height" : "Weight"}: mean absolute error (${UNIT[m]}, 95% CI)</h2>
      <div class="table-wrap"><table><thead><tr><th>Method</th><th>6 months</th><th>12 months</th><th>Invalid output rate</th></tr></thead><tbody>`;
    const methods = [...new Set(rows.filter((r) => r.measure === m).map((r) => r.method))];
    for (const meth of methods) {
      const r6 = rows.find((r) => r.method === meth && r.measure === m && r.horizon_m === 6);
      const r12 = rows.find((r) => r.method === meth && r.measure === m && r.horizon_m === 12);
      html += `<tr><td>${METHOD_NAME[meth] ?? meth}</td>${r6 ? cell(r6) : "<td>–</td>"}${r12 ? cell(r12) : "<td>–</td>"}
        <td class="num">${(((r12 ?? r6).invalid_rate) * 100).toFixed(1)}%</td></tr>`;
    }
    html += `</tbody></table></div>`;
  }
  html += `<p class="tools">Colours come from the paired comparison with the keep-percentile baseline (child-level bootstrap 95% CI): green = more accurate, red = less accurate, black = no clear difference.</p>`;
  el.innerHTML = html;
}

// ------------------------------------------------------------ chat assistant
// The server runs the model and its tools; the browser keeps the conversation and sends it with each message.
const chat = { history: [], busy: false };   // history: {role, content} of finished turns, as sent to the server

function setChatOpen(open) {
  $("#chat").classList.toggle("hidden", !open);
  document.body.classList.toggle("chat-open", open);
  $("#chat-btn").classList.toggle("on", open);
  try { localStorage.setItem("tt_chat_open", open ? "1" : ""); } catch {}
  if (open) { fitTopbar(); $("#chat-text").focus(); }
  if (state.chart) state.chart.resize();
}
function fitTopbar() {
  document.documentElement.style.setProperty("--topbar-h", `${$(".topbar").offsetHeight}px`);
}
window.addEventListener("resize", fitTopbar);

function resetChat() {
  chat.history = [];
  $("#chat-log").querySelectorAll(".msg").forEach((el) => el.remove());
  $("#chat-empty").classList.remove("hidden");
}

function chatBubble(cls) {
  const el = document.createElement("div");
  el.className = `msg ${cls}`;
  $("#chat-empty").classList.add("hidden");
  $("#chat-log").appendChild(el);
  return el;
}
const scrollChat = () => { const log = $("#chat-log"); log.scrollTop = log.scrollHeight; };

function renderBotReply(el, r) {   // action cards first (what was changed), then the reply text
  el.className = "msg bot";
  el.innerHTML = "";
  for (const a of r.actions || []) {
    const card = document.createElement("div");
    card.className = "act";
    card.innerHTML = `<span class="act-icon">✓</span><span><div class="act-detail"></div><div class="act-title"></div></span>`;
    card.querySelector(".act-detail").textContent = a.detail;
    card.querySelector(".act-title").textContent = a.title;
    el.appendChild(card);
  }
  if (r.reply) {
    const p = document.createElement("p");
    p.className = "text";
    p.textContent = r.reply;   // model text goes in as text, never as HTML
    el.appendChild(p);
  }
  if (r.error) {
    const p = document.createElement("p");
    p.className = "err";
    p.textContent = `Something went wrong: ${r.error}`;
    el.appendChild(p);
  }
}

async function afterChat(changed) {   // show what the assistant saved without losing the open chart
  if (!changed.length) return;
  const cur = state.kid?.id;
  const view = state.childView;
  if (cur == null) { showTab("child"); return loadKids(changed[0]); }   // e.g. the first child was just added
  await loadKids(cur, false);
  if (state.childView === view && changed.includes(cur)) {
    state.kid = state.kids.find((k) => k.id === cur);
    renderKidHead();
    const records = await api(`/api/children/${cur}/records`);
    if (state.childView === view) recordsChanged(records);
  }
}

async function sendChat(text) {
  text = text.trim();
  if (!text || chat.busy) return;
  if (!state.llm) {
    chatBubble("user").textContent = text;
    renderBotReply(chatBubble("bot"), { error: NO_MODEL });
    return scrollChat();
  }
  chat.busy = true;
  $("#chat-send").disabled = true;
  chatBubble("user").textContent = text;
  const pending = chatBubble("bot pending");
  const t0 = Date.now();
  const tick = () => { pending.textContent = `Thinking… ${Math.round((Date.now() - t0) / 1000)} s`; };
  tick();
  const timer = setInterval(tick, 1000);
  scrollChat();
  const messages = [...chat.history, { role: "user", content: text }];
  try {
    const showing = !$("#view-child").classList.contains("hidden") && state.kid;
    const r = await api("/api/chat", { method: "POST",
      body: JSON.stringify({ messages, child_id: showing ? state.kid.id : null }) });
    renderBotReply(pending, r);
    if (r.reply || r.actions.length) chat.history = [...messages, { role: "assistant", content: r.memo }];
    await afterChat(r.changed_children || []);
  } catch (err) {
    renderBotReply(pending, { error: err.message });
  } finally {
    clearInterval(timer);
    chat.busy = false;
    $("#chat-send").disabled = false;
    scrollChat();
  }
}

$("#chat-btn").onclick = () => setChatOpen($("#chat").classList.contains("hidden"));
$("#chat-close").onclick = () => setChatOpen(false);
$("#chat-new").onclick = resetChat;
$("#chat-form").onsubmit = (e) => {
  e.preventDefault();
  const ta = $("#chat-text");
  const text = ta.value;
  ta.value = ""; ta.style.height = "";
  sendChat(text);
};
$("#chat-text").addEventListener("keydown", (e) => {   // Enter sends, Shift+Enter adds a line
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#chat-form").requestSubmit(); }
});
$("#chat-text").addEventListener("input", (e) => {   // grow with the text
  e.target.style.height = "";
  e.target.style.height = `${e.target.scrollHeight}px`;
});
document.querySelectorAll(".chat-suggest button").forEach((b) => { b.onclick = () => sendChat(b.textContent); });

// ------------------------------------------------------------ accounts
let signup = false;
function showAuth(on, username) {
  $("#view-auth").classList.toggle("hidden", !on);
  $("#app-main").classList.toggle("hidden", on);
  $("#tabs").classList.toggle("hidden", on);
  state.username = username || null;
  $("#who").textContent = username ? `Account (${username})` : "Account";
  $("#who").title = username ? `Signed in as ${username}` : "";
}
function setMode(isSignup) {
  signup = isSignup;
  $("#auth-title").textContent = $("#auth-submit").textContent = isSignup ? "Create account" : "Log in";
  $("#auth-q").textContent = isSignup ? "Already have an account?" : "No account yet?";
  $("#auth-toggle").textContent = isSignup ? "Log in" : "Create an account";
  $("#auth-form").password.autocomplete = isSignup ? "new-password" : "current-password";
  $("#auth-error").classList.add("hidden");
}
$("#auth-toggle").onclick = () => setMode(!signup);
$("#auth-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target));
  try {
    const u = await api(signup ? "/api/auth/signup" : "/api/auth/login", { method: "POST", body: JSON.stringify(f) });
    e.target.reset();
    await enterApp(u.username);
  } catch (err) { showError("#auth-error", err); }
};
$("#logout-btn").onclick = async () => {
  await api("/api/auth/logout", { method: "POST" });
  state.kid = null; state.kids = []; state.records = [];
  resetChat(); setChatOpen(false);
  showKid(false);
  setMode(false);
  showAuth(true);
};
function openAccount() {
  const f = $("#account-form");
  f.reset();
  f.username.value = state.username || "";
  $("#account-msg").classList.add("hidden");
}
$("#account-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target));
  const msg = $("#account-msg");
  const say = (text, ok) => { msg.textContent = text; msg.className = ok ? "ok" : "error"; };
  if (f.new_password !== f.new_password2) return say("The two new passwords do not match.", false);
  try {
    const body = { current_password: f.current_password, username: f.username };
    if (f.new_password) body.new_password = f.new_password;
    const u = await api("/api/auth/me", { method: "PATCH", body: JSON.stringify(body) });
    showAuth(false, u.username);
    openAccount();
    say(f.new_password ? "Saved. Your password was changed and other devices were logged out." : "Saved.", true);
  } catch (err) { say(err.message, false); }
};
function showTab(view) {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x.dataset.view === view));
  for (const v of ["child", "accuracy", "account"]) $(`#view-${v}`).classList.toggle("hidden", v !== view);
}
async function enterApp(username) {
  showTab("child");
  showAuth(false, username);
  state.kid = null;
  showKid(false);
  await loadKids();
  let open = false;
  try { open = localStorage.getItem("tt_chat_open") === "1"; } catch {}
  if (open) setChatOpen(true);
}

// ------------------------------------------------------------ tabs
document.querySelectorAll(".tab").forEach((t) => {
  t.onclick = () => {
    showTab(t.dataset.view);
    if (t.dataset.view === "accuracy") renderAccuracy();
    if (t.dataset.view === "account") openAccount();
  };
});

(async () => {
  try {
    const s = await api("/api/status");
    state.llm = s.llm_available;
    state.provider = s.provider;
  } catch (err) {
    console.error("could not read /api/status:", err);   // carry on as if no model is available
  }
  buildPicker();
  let user = null;
  try {
    user = await api("/api/auth/me");
  } catch {
    // not logged in (or the server is unreachable): show the log-in screen
  }
  if (user) return enterApp(user.username).catch((err) => alert(err.message));
  setMode(false);
  showAuth(true);
})();
