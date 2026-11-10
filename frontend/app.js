const $ = (s) => document.querySelector(s);
const api = async (path, opts = {}) => {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = body.detail;
    throw new Error(Array.isArray(d) ? d.map((x) => x.msg).join("；") : d || res.statusText);
  }
  return body;
};

const state = { kids: [], kid: null, records: [], measure: "height", forecast: null, chart: null };
const SEX = { male: "男", female: "女" };
const UNIT = { height: "cm", weight: "kg" };
const KEY = { height: "height_cm", weight: "weight_kg" };

function fmtAge(m) {
  if (m < 24) return `${m.toFixed(1)} 个月`;
  const t = Math.round(m), y = Math.floor(t / 12), mm = t - y * 12;
  return mm ? `${y} 岁 ${mm} 个月` : `${y} 岁`;
}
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
  $("#forecast-box").classList.add("hidden");
  document.querySelectorAll("#kid-list li").forEach((li) => li.classList.toggle("active", +li.dataset.id === id));
  $("#kid-name").textContent = state.kid.name;
  $("#kid-meta").textContent = `${SEX[state.kid.sex]} · 出生于 ${state.kid.birth_date}`;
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

$("#del-kid").onclick = async () => {
  if (!confirm(`确定删除 ${state.kid.name} 和全部测量记录？`)) return;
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
      <td><button title="删除">✕</button></td>`;
    tr.querySelector("button").onclick = async () => {
      await api(`/api/records/${r.id}`, { method: "DELETE" });
      state.records = await api(`/api/children/${state.kid.id}/records`);
      state.forecast = null;
      $("#forecast-box").classList.add("hidden");
      renderRecords(); renderChart();
    };
    tb.appendChild(tr);
  }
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
    { label: "历史", data: pts, borderColor: css("--accent"), backgroundColor: css("--accent"), borderWidth: 2.5, pointRadius: 3.5 },
  ];
  if (state.forecast && pts.length) {
    const f = state.forecast.predictions.map((p) => ({ x: p.target_age_months / 12, y: p[key] }));
    ds.push({ label: "预测", data: [pts[pts.length - 1], ...f], borderColor: css("--forecast"), backgroundColor: css("--forecast"),
      borderDash: [6, 5], borderWidth: 2.5, pointRadius: (c) => (c.dataIndex === 0 ? 0 : 5) });
  }
  const opts = {
    responsive: true, maintainAspectRatio: false, animation: false, parsing: false,
    interaction: { mode: "nearest", intersect: false },
    scales: {
      x: { type: "linear", title: { display: true, text: "年龄（岁）", color: css("--muted") },
           ticks: { color: css("--muted") }, grid: { color: css("--line") } },
      y: { title: { display: true, text: `${m === "height" ? "身高" : "体重"}（${UNIT[m]}）`, color: css("--muted") },
           ticks: { color: css("--muted") }, grid: { color: css("--line") } },
    },
    plugins: {
      legend: { labels: { color: css("--ink"), filter: (i) => ["历史", "预测", "P50"].includes(i.text) } },
      tooltip: { filter: (i) => ["历史", "预测"].includes(i.dataset.label),
        callbacks: { label: (c) => `${c.dataset.label}：${c.parsed.y.toFixed(1)} ${UNIT[m]}（${fmtAge(c.parsed.x * 12)}）` } },
    },
  };
  if (state.chart) state.chart.destroy();
  state.chart = new Chart($("#chart"), { type: "line", data: { datasets: ds }, options: opts });
}

// ------------------------------------------------------------ forecast
$("#forecast-btn").onclick = async () => {
  const [method, tier] = $("#method").value.split(":");
  const btn = $("#forecast-btn");
  btn.disabled = true; btn.textContent = method === "agent" ? "Agent 计算中…" : "计算中…";
  try {
    state.forecast = await api(`/api/children/${state.kid.id}/forecast`, {
      method: "POST", body: JSON.stringify({ method, tier: +tier }) });
    renderForecast(); renderChart();
  } catch (err) { alert(err.message); }
  finally { btn.disabled = false; btn.textContent = "预测 6 / 12 个月"; }
};

const CAT = { short: "偏矮（<P3）", normal: "正常", tall: "偏高（>P97）", underweight: "偏瘦", healthy: "正常",
  overweight: "超重", obese: "肥胖", unknown: "–" };

function renderForecast() {
  const f = state.forecast, box = $("#forecast-box");
  const name = f.method === "keep_z" ? "基线：保持百分位" : `AI Agent（第 ${f.method.slice(-1)} 档工具）`;
  box.innerHTML = `
    ${f.notice ? `<p class="notice"></p>` : ""}
    <h2>预测结果 <span class="muted" style="font-weight:400">· ${name}</span></h2>
    <div class="pred-cards">${f.predictions.map((p, i) => `
      <div class="pred-card"><div class="muted">${i === 0 ? "6" : "12"} 个月后（${fmtAge(p.target_age_months)}）</div>
        身高 <b>${p.height_cm?.toFixed(1) ?? "–"}</b> cm · 体重 <b>${p.weight_kg?.toFixed(1) ?? "–"}</b> kg
        <div class="muted">身高：${CAT[p.height_category] ?? "–"} · BMI：${CAT[p.bmi_category] ?? "–"}</div></div>`).join("")}
    </div>
    ${f.explanation ? `<p class="expl"></p>` : ""}
    ${f.served_model ? `<p class="tools">模型：${f.served_model}</p>` : ""}
    ${f.tool_calls?.length ? `<p class="tools">Agent 调用了 ${f.tool_calls.length} 次工具：${[...new Set(f.tool_calls.map((t) => t.name))].join("、")}</p>` : ""}
    <p class="tools">预测仅供参考，不能代替医生的判断。</p>`;
  if (f.notice) box.querySelector(".notice").textContent = f.notice;
  if (f.explanation) box.querySelector(".expl").textContent = f.explanation;
  box.classList.remove("hidden");
}

// ------------------------------------------------------------ accuracy view
const METHOD_NAME = { keep_z: "保持百分位（基线）", keep_z_mean3: "近 3 次平均百分位", z_trend: "百分位趋势外推",
  agent_tier0: "Agent · 无工具", agent_tier1: "Agent · 第 1 档", agent_tier2: "Agent · 第 2 档", agent_tier3: "Agent · 第 3 档" };

async function renderAccuracy() {
  const el = $("#acc-content");
  const d = await api("/api/accuracy");
  if (!d.available) { el.innerHTML = `<p class="muted">还没有结果。请先运行 notebooks/evaluation.ipynb。</p>`; return; }
  const rows = d.summary;
  // colour by the paired comparison against keep_z (child-bootstrap CI of the error difference)
  const verdict = Object.fromEntries((d.paired || []).filter((p) => p.b === "keep_z")
    .map((p) => [`${p.a}|${p.measure}|${p.horizon_m}`, p.verdict]));
  const cell = (r) => {
    const v = verdict[`${r.method}|${r.measure}|${r.horizon_m}`];
    const cls = v === "a better" ? "better" : v === "b better" ? "worse" : "";
    return `<td class="num ${cls}">${r.MAE.toFixed(2)} <span class="muted">[${r.MAE_CI_low.toFixed(2)}, ${r.MAE_CI_high.toFixed(2)}]</span></td>`;
  };
  let html = `<p>运行 <b>${d.run}</b> · ${d.split === "test" ? "测试集" : "开发集"} · ${d.n_children} 个孩子 · ${d.n_tasks} 道题
    ${d.model ? `· 模型 ${d.model} · 每题 ${d.reps} 次` : "· 只运行了基线（未配置 API key）"}</p>`;
  for (const m of ["height", "weight"]) {
    html += `<h2 style="margin-top:16px">${m === "height" ? "身高" : "体重"}：平均绝对误差（${UNIT[m]}，95% 置信区间）</h2>
      <div class="table-wrap"><table><thead><tr><th>方法</th><th>6 个月</th><th>12 个月</th><th>无效输出率</th></tr></thead><tbody>`;
    const methods = [...new Set(rows.filter((r) => r.measure === m).map((r) => r.method))];
    for (const meth of methods) {
      const r6 = rows.find((r) => r.method === meth && r.measure === m && r.horizon_m === 6);
      const r12 = rows.find((r) => r.method === meth && r.measure === m && r.horizon_m === 12);
      html += `<tr><td>${METHOD_NAME[meth] ?? meth}</td>${r6 ? cell(r6) : "<td>–</td>"}${r12 ? cell(r12) : "<td>–</td>"}
        <td class="num">${(((r12 ?? r6).invalid_rate) * 100).toFixed(1)}%</td></tr>`;
    }
    html += `</tbody></table></div>`;
  }
  html += `<p class="tools">颜色来自和基线的配对比较（按孩子 bootstrap 的 95% 置信区间）：绿色表示比“保持百分位”更准，红色表示更差，黑色表示差别不显著。</p>`;
  el.innerHTML = html;
}

// ------------------------------------------------------------ tabs
document.querySelectorAll(".tab").forEach((t) => {
  t.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    $("#view-child").classList.toggle("hidden", t.dataset.view !== "child");
    $("#view-accuracy").classList.toggle("hidden", t.dataset.view !== "accuracy");
    if (t.dataset.view === "accuracy") renderAccuracy();
  };
});

(async () => {
  const s = await api("/api/status");
  if (!s.llm_available) {
    const sel = $("#method");
    sel.value = "keep_z:0";
    [...sel.options].forEach((o) => { if (o.value.startsWith("agent")) o.text += "（需 API key 或 Ollama）"; });
  }
  await loadKids();
})();
