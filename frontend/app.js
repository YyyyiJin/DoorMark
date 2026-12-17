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
function fmtAgeTick(months) {
  const age = Math.round(months);
  const years = Math.floor(age / 12), rest = age % 12;
  if (!years) return `${rest}m`;
  return rest ? `${years}y${rest}m` : `${years}y`;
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
    clearForecasts();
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
  clearForecasts();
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
  const pts = state.records.filter((r) => r[key] != null).map((r) => ({ x: r.age_months, y: r[key] }));
  const lastAge = state.records.length ? state.records[state.records.length - 1].age_months : 24;
  const firstAge = state.records.length ? state.records[0].age_months : 0;
  const start = Math.max(0, firstAge - 3), end = Math.min(240, lastAge + 15);
  const ref = await api(`/api/reference?sex=${state.kid.sex}&measure=${m}&start=${start}&end=${end}`);
  if (state.childView !== view || state.chartDraw !== draw) return;
  const line = (c) => ref.points.map((p) => ({ x: p.age_months, y: p[c] }));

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
      const fp = f.result.predictions.map((p) => ({ x: p.target_age_months, y: p[key] })).filter((p) => p.y != null);
      const rg = meth.rec ? (f.result.ranges || []).filter((r) => r[key]) : [];
      if (rg.length) {   // shaded "likely" band: upper edge filled down to the lower edge (the next dataset)
        const edge = (j) => [pts[pts.length - 1], ...rg.map((r) => ({ x: r.target_age_months, y: r[key][j] }))];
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
      x: { type: "linear", title: { display: true, text: "Age", color: css("--muted") },
           ticks: { color: css("--muted"), precision: 0, callback: fmtAgeTick }, grid: { color: css("--line") } },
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
        callbacks: { title: ([c]) => fmtAgeTick(c.parsed.x), label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(1)} ${UNIT[m]} (${fmtAge(c.parsed.x)})` } },
    },
  };
  clearChart();
  state.chart = new Chart($("#chart"), { type: "line", data: { datasets: ds }, options: opts });
}

// ------------------------------------------------------------ forecast
// The app shows one forecast: the method evaluation/results/recommendation.json names for the child's age (keep percentile
// under 9 y, ridge from 9 y; z_trend for height at 10-18 y when the height percentile moved 10+ points in a year;
// keep percentile without the file), with its measured error range. The AI agents and the other study methods are
// research results only (Accuracy page); the app never serves them as a forecast.
const METHODS = [
  { id: "rec", label: "Forecast", body: { method: "recommended" }, color: "#d9822b", rec: true },
];
const RANGE = "Likely range", RANGE_LOW = "Likely range (low)", RANGE_FILL = "rgba(217, 130, 43, 0.35)";
const SHORT_NAME = { keep_z: "keep percentile", ridge_z: "ridge model", z_trend: "recent percentile trend" };
// the method line under the cards: one method, or the age band's method with z_trend for height (the swing rule)
const methodName = (r) => r.height_method && r.height_method !== r.method
  ? `height: ${SHORT_NAME[r.height_method] ?? r.height_method} · weight: ${SHORT_NAME[r.method] ?? r.method}`
  : SHORT_NAME[r.method] ?? r.method;
state.forecasts = {};              // method id -> {status: "working" | "ok" | "failed", result?, error?}
state.hidden = new Set();          // legend items the user switched off

function clearForecasts() {
  state.forecasts = {};
  $("#forecast-box").classList.add("hidden");
}

async function runMethod(m) {
  if (!state.kid || !state.records.length) return;
  const token = {}, kidId = state.kid.id;
  state.forecasts[m.id] = { status: "working", token };
  renderForecast();
  let entry;
  try {
    entry = { status: "ok", result: await api(`/api/children/${kidId}/forecast`, { method: "POST", body: JSON.stringify(m.body) }) };
  } catch (err) { entry = { status: "failed", error: err.message }; }
  if (state.forecasts[m.id]?.token !== token) return;   // child changed, or re-run since
  state.forecasts[m.id] = entry;
  renderForecast(); renderChart();
}

function refreshForecasts() {   // (re)compute the forecast, e.g. after measurements change
  METHODS.forEach(runMethod);
}

function renderForecast() {
  const box = $("#forecast-box");
  const f = state.forecasts.rec;
  if (!f) { box.classList.add("hidden"); return; }
  const lastAge = state.records[state.records.length - 1].age_months;
  const r = f.status === "ok" ? f.result : null;
  const body = (i) => {
    if (f.status === "working") return `<p class="muted">calculating…</p>`;
    if (!r) return `<p class="muted">no forecast</p>`;
    const p = r.predictions[i], rr = r.ranges?.[i];
    const one = (k, u, lab) => `<div class="one"><span class="one-lab">${lab}</span><b>${p[k]?.toFixed(1) ?? "–"}</b> ${u}${
      rr?.[k] ? `<span class="rng">likely ${rr[k][0].toFixed(1)}–${rr[k][1].toFixed(1)} ${u}</span>` : ""}</div>`;
    return `<div class="one-grid">${one("height_cm", "cm", "Height")}${one("weight_kg", "kg", "Weight")}</div>
      <div class="pred-method">${methodName(r)}</div>`;
  };
  const card = (i) => {
    const age = lastAge + (i ? 12 : 6);
    return `<div class="pred-card"><div class="pred-when">In ${i ? 12 : 6} months</div>
      <div class="pred-date">${fmtDate(ageToDate(age))} <span>· age ${fmtAge(age)}</span></div>${body(i)}</div>`;
  };
  const ev = r?.range_evidence;
  const info = f.status === "failed" ? `<p class="notice" data-err="1"></p>` : !r ? "" : `<p class="summary" data-sum="1"></p>
    ${r.notice ? `<p class="notice" data-notice="1"></p>` : ""}
    <p class="tools">${r.ranges ? `<b>Likely range:</b> the middle ${r.coverage ? r.coverage[1] - r.coverage[0] : 80}% of the errors this method made on comparable forecasts in the study (up to ${ev?.n ?? "?"} forecasts from ${ev?.children ?? "?"} children). The study children were born around 1928–29 in one city, so the range describes past errors, not a guarantee.` : "<b>No range shown:</b> <span data-note=\"1\"></span>."}
    ${r.ranges && r.range_note ? ` Note: <span data-note="1"></span>.` : ""}
    <button class="link" id="how-accurate">How accurate is this?</button></p>`;
  box.innerHTML = `<h2>Forecast</h2>
    <div class="pred-cards">${card(0)}${card(1)}</div>
    ${info}
    <p class="tools">Forecasts are for information only and do not replace a doctor's assessment.</p>`;
  box.querySelectorAll("[data-sum]").forEach((el) => { el.textContent = r.summary || ""; });   // contains the child's name
  box.querySelectorAll("[data-note]").forEach((el) => { el.textContent = r.range_note || ""; });
  box.querySelectorAll("[data-notice]").forEach((el) => { el.textContent = r.notice; });
  box.querySelectorAll("[data-err]").forEach((el) => { el.textContent = f.error; });
  const how = $("#how-accurate");
  if (how) how.onclick = () => document.querySelector('.tab[data-view="accuracy"]').click();
  box.classList.remove("hidden");
}

// ------------------------------------------------------------ accuracy view
const METHOD_NAME = { keep_z: "Keep percentile (baseline)", keep_z_mean3: "Mean percentile of last 3", z_trend: "Percentile trend",
  ridge_z: "Ridge on percentile trend",
  agent_tier0: "Agent · no tools", agent_tier1: "Agent · tier 1", agent_tier2: "Agent · tier 2", agent_tier3: "Agent · tier 3" };

// The recommended method, why it was chosen and its measured error ranges (evaluation/results/recommendation.json).
const BAND_NAME = (b) => b[0] === 0 ? "under 2 years" : b[1] >= 240 ? `${b[0] / 12} years and over` : `${b[0] / 12}–${b[1] / 12} years`;
async function renderRecommendation() {
  const el = $("#acc-rec");
  let r;
  try { r = await api("/api/recommendation"); } catch (err) { el.innerHTML = loadError("the forecast method", err); return; }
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
  html += `</tbody></table></div>`;
  const sr = r.swing_rule;
  if (sr) {
    const t = sr.test_height_mae || {}, d = sr.dev_height_mae || {};
    const cm = (o, h) => Object.entries(o).map(([m, v]) => `${METHOD_NAME[m] ?? m} ${v[h]?.toFixed(2) ?? "–"}`).join(", ");
    html += `<h3 style="margin-top:14px">Exception: height of 10–18 year olds whose percentile moved</h3>
      <p>When the child is ${sr.ages_months[0] / 12}–${sr.ages_months[1] / 12} years old at the last visit and the height
      percentile moved by at least ${sr.min_swing} points over the last ${sr.lookback_months} months, the height forecast
      follows the recent trend (${METHOD_NAME[sr.method] ?? sr.method}); weight keeps the age band's method. This rule
      was chosen after seeing the test results (a subgroup analysis), so it is not a pre-planned result.
      Height error on the ${sr.test_children} test children it covers: 6 months ${cm(t, "6")} cm; 12 months ${cm(t, "12")} cm.
      On the ${sr.dev_children} dev children it covers: 6 months ${cm(d, "6")} cm; 12 months ${cm(d, "12")} cm.
      Its height range: 6 months ${rng(sr.range?.["6"], "cm")}; 12 months ${rng(sr.range?.["12"], "cm")}.</p>`;
  }
  el.innerHTML = html + `<h2 style="margin-top:20px">Every method compared</h2>`;
}

const esc = (t) => t.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
// Say what failed instead of leaving the page blank (server stopped, or an error in the server's log).
const loadError = (what, err) => `<p class="notice">Could not load ${what}: ${esc(err.message || String(err))}. Check that the
  server is running (the terminal with uvicorn shows the error), then reload the page.</p>`;

async function renderAccuracy() {
  const el = $("#acc-content");
  renderRecommendation().catch((err) => { $("#acc-rec").innerHTML = loadError("the forecast method", err); });
  let d;
  try { d = await api("/api/accuracy"); } catch (err) { el.innerHTML = loadError("the accuracy results", err); return; }
  try { renderAccuracyTables(el, d); } catch (err) { el.innerHTML = loadError("the accuracy results", err); console.error(err); }
}

function renderAccuracyTables(el, d) {
  if (!d.available) { el.innerHTML = `<p class="muted">No results yet. Run evaluation/scripts/paper_results.py --app-summary evaluation/results/latest_summary.json.</p>`; return; }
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
const chat = { busy: false };   // the server keeps the conversation (memory); the page only shows it

// remember: store the parent's choice (open by default on wide screens until they close it); logging out does not
function setChatOpen(open, remember = true) {
  $("#chat").classList.toggle("hidden", !open);
  document.body.classList.toggle("chat-open", open);
  $("#chat-btn").classList.toggle("on", open);
  if (remember) { try { localStorage.setItem("tt_chat_open", open ? "1" : "0"); } catch {} }
  if (open) { fitTopbar(); $("#chat-text").focus(); }
  if (state.chart) state.chart.resize();
}
function fitTopbar() {
  document.documentElement.style.setProperty("--topbar-h", `${$(".topbar").offsetHeight}px`);
}
window.addEventListener("resize", fitTopbar);

function resetChat() {   // empty the panel (on logout, and before showing the saved conversation)
  $("#chat-log").querySelectorAll(".msg").forEach((el) => el.remove());
  $("#chat-empty").classList.remove("hidden");
}
async function newChat() {   // the server starts a new conversation and keeps the old one as a summary
  if (chat.busy) return;
  resetChat();
  try { await api("/api/chat/new", { method: "POST" }); } catch {}
}
async function loadChatHistory() {   // the conversation since the last "new conversation", after a reload or login
  resetChat();
  let r;
  try { r = await api("/api/chat/history"); } catch { return; }
  for (const m of r.messages || []) {
    if (m.role === "user") chatBubble("user").textContent = m.text || "";
    else renderBotReply(chatBubble("bot"), { reply: m.reply, actions: m.actions || [] });
  }
  scrollChat();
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
  if (r.error) {   // why the reply failed; the raw error (status code, models tried) under Details
    const box = document.createElement("div");
    box.className = "err";
    box.innerHTML = `<div class="err-title">Couldn't answer</div><div class="err-why"></div>`;
    box.querySelector(".err-why").textContent = r.error.charAt(0).toUpperCase() + r.error.slice(1) + ".";
    if (r.error_detail) {
      const d = document.createElement("details");
      d.innerHTML = "<summary>Details</summary><code></code>";
      d.querySelector("code").textContent = r.error_detail;
      box.appendChild(d);
    }
    el.appendChild(box);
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
  // the server always answers within its time limit (chat.CHAT_DEADLINE_S); this only catches a lost connection
  const ctl = new AbortController();
  const abort = setTimeout(() => ctl.abort(), 300000);
  try {
    const showing = !$("#view-child").classList.contains("hidden") && state.kid;
    const r = await api("/api/chat", { method: "POST",
      body: JSON.stringify({ messages: [{ role: "user", content: text }], child_id: showing ? state.kid.id : null }),
      signal: ctl.signal });
    renderBotReply(pending, r);
    await afterChat(r.changed_children || []);
  } catch (err) {
    renderBotReply(pending, { error: err.name === "AbortError" ? "no answer from the server; please try again" : err.message });
  } finally {
    clearTimeout(abort);
    clearInterval(timer);
    chat.busy = false;
    $("#chat-send").disabled = false;
    scrollChat();
  }
}

$("#chat-btn").onclick = () => setChatOpen($("#chat").classList.contains("hidden"));
$("#chat-close").onclick = () => setChatOpen(false);
$("#chat-new").onclick = newChat;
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
  resetChat(); setChatOpen(false, false);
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
  await loadChatHistory();
  // open by default beside the page on a wide screen; on a phone the panel covers the page, so it waits for the button
  let saved = null;
  try { saved = localStorage.getItem("tt_chat_open"); } catch {}
  const wide = window.matchMedia("(min-width: 1000px)").matches;
  if (saved === "1" || (saved !== "0" && wide)) setChatOpen(true, false);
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
