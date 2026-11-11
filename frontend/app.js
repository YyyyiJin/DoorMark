const $ = (s) => document.querySelector(s);
const api = async (path, opts = {}) => {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await res.json().catch(() => ({}));
  if (res.status === 401 && !path.startsWith("/api/auth/")) { showAuth(true); throw new Error("please log in"); }
  if (!res.ok) {
    const d = body.detail;
    throw new Error(Array.isArray(d) ? d.map((x) => x.msg).join("；") : d || res.statusText);
  }
  return body;
};

const state = { kids: [], kid: null, records: [], measure: "height", forecast: null, chart: null };
const SEX = { male: "Boy", female: "Girl" };
const UNIT = { height: "cm", weight: "kg" };
const KEY = { height: "height_cm", weight: "weight_kg" };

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
async function loadKids(selectId) {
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
  if (want && state.kids.some((k) => k.id === want)) await selectKid(want);
  else showKid(false);
}

function showKid(on) {
  $("#kid-detail").classList.toggle("hidden", !on);
  $("#no-kid").classList.toggle("hidden", on);
}

async function selectKid(id) {
  state.kid = state.kids.find((k) => k.id === id);
  state.forecast = null;
  closeEditKid();
  $("#forecast-box").classList.add("hidden");
  document.querySelectorAll("#kid-list li").forEach((li) => li.classList.toggle("active", +li.dataset.id === id));
  $("#kid-name").textContent = state.kid.name;
  $("#kid-meta").textContent = `${SEX[state.kid.sex]} · born ${state.kid.birth_date}`;
  showKid(true);
  state.records = await api(`/api/children/${id}/records`);
  renderRecords();
  await renderChart();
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
  } catch (err) {
    $("#edit-kid-error").textContent = err.message;
    $("#edit-kid-error").classList.remove("hidden");
  }
};

$("#del-kid").onclick = async () => {
  if (!confirm(`Delete ${state.kid.name} and all measurements?`)) return;
  await api(`/api/children/${state.kid.id}`, { method: "DELETE" });
  state.kid = null;
  await loadKids();
};

$("#demo-btn").onclick = async () => {
  const r = await api("/api/demo", { method: "POST" });
  await loadKids(r.created[0]);
};

// ------------------------------------------------------------ records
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
      await api(`/api/records/${r.id}`, { method: "DELETE" });
      state.records = await api(`/api/children/${state.kid.id}/records`);
      recordsChanged();
    };
    tr.querySelector(".rec-edit").onclick = () => editRecordRow(tr, r);
    tb.appendChild(tr);
  }
}

function recordsChanged() {
  state.forecast = null;
  $("#forecast-box").classList.add("hidden");
  renderRecords(); renderChart();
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
    const h = q("height_cm").value, w = q("weight_kg").value;
    const body = { date: q("date").value, height_cm: h ? +h : null, weight_kg: w ? +w : null };
    $("#rec-error").classList.add("hidden");
    try {
      state.records = await api(`/api/records/${r.id}`, { method: "PUT", body: JSON.stringify(body) });
      recordsChanged();
    } catch (err) {
      $("#rec-error").textContent = err.message;
      $("#rec-error").classList.remove("hidden");
    }
  };
}

$("#rec-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target));
  const body = { date: f.date, height_cm: f.height_cm ? +f.height_cm : null, weight_kg: f.weight_kg ? +f.weight_kg : null };
  $("#rec-error").classList.add("hidden");
  try {
    state.records = await api(`/api/children/${state.kid.id}/records`, { method: "POST", body: JSON.stringify(body) });
    e.target.reset();
    state.forecast = null;
    $("#forecast-box").classList.add("hidden");
    renderRecords(); renderChart();
  } catch (err) {
    $("#rec-error").textContent = err.message;
    $("#rec-error").classList.remove("hidden");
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

async function renderChart() {
  const m = state.measure, key = KEY[m];
  const pts = state.records.filter((r) => r[key] != null).map((r) => ({ x: r.age_months / 12, y: r[key] }));
  const lastAge = state.records.length ? state.records[state.records.length - 1].age_months : 24;
  const firstAge = state.records.length ? state.records[0].age_months : 0;
  const start = Math.max(0, firstAge - 3), end = Math.min(240, lastAge + 15);
  const ref = await api(`/api/reference?sex=${state.kid.sex}&measure=${m}&start=${start}&end=${end}`);
  const line = (c) => ref.points.map((p) => ({ x: p.age_months / 12, y: p[c] }));

  const ds = [
    { label: "P97", data: line("p97"), borderWidth: 0, pointRadius: 0, fill: "+1", backgroundColor: css("--band") },
    { label: "P3", data: line("p3"), borderWidth: 0, pointRadius: 0, fill: false },
    { label: "P50", data: line("p50"), borderColor: css("--mid"), borderDash: [4, 4], borderWidth: 1, pointRadius: 0 },
    { label: "Measured", data: pts, borderColor: css("--accent"), backgroundColor: css("--accent"), borderWidth: 2.5, pointRadius: 3.5 },
  ];
  if (state.forecast && pts.length) {
    const f = state.forecast.predictions.map((p) => ({ x: p.target_age_months / 12, y: p[key] }));
    ds.push({ label: "Forecast", data: [pts[pts.length - 1], ...f], borderColor: css("--forecast"), backgroundColor: css("--forecast"),
      borderDash: [6, 5], borderWidth: 2.5, pointRadius: (c) => (c.dataIndex === 0 ? 0 : 5) });
  }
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
      legend: { labels: { color: css("--ink"), filter: (i) => ["Measured", "Forecast", "P50"].includes(i.text) } },
      tooltip: { filter: (i) => ["Measured", "Forecast"].includes(i.dataset.label),
        callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(1)} ${UNIT[m]} (${fmtAge(c.parsed.x * 12)})` } },
    },
  };
  if (state.chart) state.chart.destroy();
  state.chart = new Chart($("#chart"), { type: "line", data: { datasets: ds }, options: opts });
}

// ------------------------------------------------------------ forecast
$("#forecast-btn").onclick = async () => {
  const [method, tier] = $("#method").value.split(":");
  const btn = $("#forecast-btn");
  btn.disabled = true; btn.textContent = method === "agent" ? "Agent working…" : "Calculating…";
  try {
    state.forecast = await api(`/api/children/${state.kid.id}/forecast`, {
      method: "POST", body: JSON.stringify({ method, tier: +tier }) });
    renderForecast(); renderChart();
  } catch (err) { alert(err.message); }
  finally { btn.disabled = false; btn.textContent = "Forecast 6 / 12 months"; }
};

const CAT = { short: "short (<P3)", normal: "normal", tall: "tall (>P97)", underweight: "underweight", healthy: "healthy",
  overweight: "overweight", obese: "obese", unknown: "–" };

function renderForecast() {
  const f = state.forecast, box = $("#forecast-box");
  const name = f.method === "keep_z" ? "Baseline: keep percentile" : `AI agent (tool tier ${f.method.slice(-1)})`;
  box.innerHTML = `
    ${f.notice ? `<p class="notice"></p>` : ""}
    <h2>Forecast <span class="muted" style="font-weight:400">· ${name}</span></h2>
    <div class="pred-cards">${f.predictions.map((p, i) => `
      <div class="pred-card"><div class="pred-when">In ${i === 0 ? "6" : "12"} months</div>
        <div class="pred-date">${fmtDate(ageToDate(p.target_age_months))} <span>· age ${fmtAge(p.target_age_months)}</span></div>
        Height <b>${p.height_cm?.toFixed(1) ?? "–"}</b> cm · Weight <b>${p.weight_kg?.toFixed(1) ?? "–"}</b> kg
        <div class="muted">Height: ${CAT[p.height_category] ?? "–"} · BMI: ${CAT[p.bmi_category] ?? "–"}</div></div>`).join("")}
    </div>
    ${f.explanation ? `<p class="expl"></p>` : ""}
    ${f.served_model ? `<p class="tools">Model: ${f.served_model}</p>` : ""}
    ${f.tool_calls?.length ? `<p class="tools">The agent made ${f.tool_calls.length} tool calls: ${[...new Set(f.tool_calls.map((t) => t.name))].join(", ")}</p>` : ""}
    <p class="tools">Forecasts are for information only and do not replace a doctor's assessment.</p>`;
  if (f.notice) box.querySelector(".notice").textContent = f.notice;
  if (f.explanation) box.querySelector(".expl").textContent = f.explanation;
  box.classList.remove("hidden");
}

// ------------------------------------------------------------ accuracy view
const METHOD_NAME = { keep_z: "Keep percentile (baseline)", keep_z_mean3: "Mean percentile of last 3", z_trend: "Percentile trend",
  agent_tier0: "Agent · no tools", agent_tier1: "Agent · tier 1", agent_tier2: "Agent · tier 2", agent_tier3: "Agent · tier 3" };

async function renderAccuracy() {
  const el = $("#acc-content");
  const d = await api("/api/accuracy");
  if (!d.available) { el.innerHTML = `<p class="muted">No results yet. Run notebooks/evaluation.ipynb first.</p>`; return; }
  const rows = d.summary;
  // colour by the paired comparison against keep_z (child-bootstrap CI of the error difference)
  const verdict = Object.fromEntries((d.paired || []).filter((p) => p.b === "keep_z")
    .map((p) => [`${p.a}|${p.measure}|${p.horizon_m}`, p.verdict]));
  const cell = (r) => {
    const v = verdict[`${r.method}|${r.measure}|${r.horizon_m}`];
    const cls = v === "a better" ? "better" : v === "b better" ? "worse" : "";
    return `<td class="num ${cls}">${r.MAE.toFixed(2)} <span class="muted">[${r.MAE_CI_low.toFixed(2)}, ${r.MAE_CI_high.toFixed(2)}]</span></td>`;
  };
  let html = `<p>Run <b>${d.run}</b> · ${d.split === "test" ? "test" : "dev"} set · ${d.n_children} children · ${d.n_tasks} tasks
    ${d.model ? `· model ${d.model} · ${d.reps} run(s) per task` : "· baselines only (no model configured)"}</p>`;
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
  } catch (err) {
    $("#auth-error").textContent = err.message;
    $("#auth-error").classList.remove("hidden");
  }
};
$("#logout-btn").onclick = async () => {
  await api("/api/auth/logout", { method: "POST" });
  state.kid = null; state.kids = []; state.records = [];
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
}

// ------------------------------------------------------------ tabs
document.querySelectorAll(".tab").forEach((t) => {
  t.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    for (const v of ["child", "accuracy", "account"]) $(`#view-${v}`).classList.toggle("hidden", t.dataset.view !== v);
    if (t.dataset.view === "accuracy") renderAccuracy();
    if (t.dataset.view === "account") openAccount();
  };
});

(async () => {
  const s = await api("/api/status");
  if (!s.llm_available) {
    const sel = $("#method");
    sel.value = "keep_z:0";
    [...sel.options].forEach((o) => { if (o.value.startsWith("agent")) o.text += " (needs an API key or Ollama)"; });
  }
  try {
    const u = await api("/api/auth/me");
    await enterApp(u.username);
  } catch {
    setMode(false);
    showAuth(true);
  }
})();
