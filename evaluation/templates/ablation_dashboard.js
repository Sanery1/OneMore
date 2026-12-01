let CURRENT_REPORT = INITIAL_REPORT || null;
let CURRENT_DATASET = null;
let CURRENT_SAVED_STAGE = "overall_before_vs_after";
let SELECTED_CASE_ID = null;

const METRIC_SERIES = [
  { key: "hit_at_1", label: "Hit@1", color: "#0EA5E9" },
  { key: "hit_at_3", label: "Hit@3", color: "#10B981" },
  { key: "hit_at_5", label: "Hit@5", color: "#6366F1" },
  { key: "mrr", label: "MRR", color: "#F59E0B" },
  { key: "ndcg_at_k", label: "NDCG@K", color: "#EC4899" },
];

const DATASET_LABELS = {
  short: "27 条短卡片全量集（91 题）",
  short_lite: "27 条短卡片精简集（Lite）",
  longdoc: "50 万字长文档标准集（50 题）",
  longdoc_hard: "50 万字长文档口语难题集（Hard Set）",
};

const SAVED_STAGE_LABELS = {
  overall_before_vs_after: "端到端 Before → After 救回",
  sota_rerank_vs_bge: "SOTA 精排 (Qwen3/双路) vs BGE 救回",
  embedding_bge_m3: "实验 G · Embedding (BGE-M3)",
  chunking_best: "分片策略优化救回",
  heterogeneous_rewrite: "实验 F · 三视角异构改写救回",
};

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function pct(v) {
  if (v == null || Number.isNaN(Number(v))) return "—";
  return (Number(v) * 100).toFixed(1) + "%";
}

function deltaSpan(label, d) {
  const n = Number(d || 0);
  const cls = n > 0.0005 ? "delta-pos" : n < -0.0005 ? "delta-neg" : "delta-zero";
  const sign = n > 0 ? "+" : "";
  return `<span class="delta-pill ${cls}">${esc(label)} ${sign}${(n * 100).toFixed(1)}%</span>`;
}

function initPage() {
  const modeDot = document.getElementById("modeDot");
  const modeText = document.getElementById("modeText");
  if (ABLATION_META && ABLATION_META.mode === "online") {
    modeText.textContent = "在线实时模式";
    document.getElementById("btnRefresh").style.display = "inline-flex";
    document.getElementById("ragDashLink").style.display = "inline-flex";
    document.getElementById("traceDashLink").style.display = "inline-flex";
  } else {
    modeDot.classList.add("offline");
    modeText.textContent = "离线白皮书快照";
  }
  renderAll();
}

async function refreshAblation() {
  if (!ABLATION_META || !ABLATION_META.api_endpoint) return;
  try {
    const resp = await fetch(ABLATION_META.api_endpoint);
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const data = await resp.json();
    if (data && data.report) {
      CURRENT_REPORT = data.report;
      renderAll();
    }
  } catch (err) {
    alert("刷新 Step 4 报告失败: " + err.message);
  }
}

function downloadAblationJson() {
  if (!CURRENT_REPORT) return;
  const blob = new Blob([JSON.stringify(CURRENT_REPORT, null, 2)], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "step4_ablation_report.json";
  a.click();
}

function activeDs() {
  if (!CURRENT_REPORT || !CURRENT_REPORT.datasets) return null;
  const order = CURRENT_REPORT.dataset_order || Object.keys(CURRENT_REPORT.datasets);
  if (!CURRENT_DATASET || !CURRENT_REPORT.datasets[CURRENT_DATASET]) {
    CURRENT_DATASET = order[0] || null;
  }
  return CURRENT_DATASET ? CURRENT_REPORT.datasets[CURRENT_DATASET] : null;
}

function switchDataset(dsKey) {
  CURRENT_DATASET = dsKey;
  SELECTED_CASE_ID = null;
  renderAll();
}

function renderAll() {
  const ds = activeDs();
  if (!ds) {
    document.getElementById("appRoot").innerHTML =
      `<div class="panel"><div class="empty-state">尚未生成 Step 4 Before vs After 实验报告。<br/>请先运行 <code>python -m evaluation.cli ablate</code> 生成消融报告。</div></div>`;
    return;
  }
  renderDatasetTabs(ds);
  renderKpis(ds);
  renderAttribution(ds);
  renderGroupedChart(ds);
  renderScatterChart(ds);
  renderStrategyTable(ds);
  renderSavedStageTabs(ds);
  renderSavedCaseList();
  renderFooter();
}

function renderDatasetTabs(ds) {
  const order = CURRENT_REPORT.dataset_order || Object.keys(CURRENT_REPORT.datasets);
  document.getElementById("datasetTabs").innerHTML = order
    .map((k) => `<button class="tab-btn ${k === CURRENT_DATASET ? "active" : ""}" onclick="switchDataset('${esc(k)}')">${esc(DATASET_LABELS[k] || k)}</button>`)
    .join("");
  document.getElementById("datasetMeta").textContent =
    `题集: ${ds.suite_name} · ${ds.total_cases} 题 (正 ${ds.positive_cases} / 负 ${ds.negative_cases}) · Top-${ds.top_k} · 本集耗时 ${ds.elapsed_s}s`;
}

function findStrategy(ds, key) {
  return (ds.strategies || []).find((s) => s.key === key) || null;
}

function renderKpis(ds) {
  const a2 = findStrategy(ds, "A_baseline");
  const eAfter = findStrategy(ds, "E_bge_rerank");
  const attr = ds.attribution || {};
  const e2e = attr.end_to_end_gain_before_vs_after || {};
  const emb = attr.embedding_gain_vs_minilm || {};

  const bHit1 = a2 ? a2.metrics.hit_at_1 : 0;
  const aHit1 = eAfter ? eAfter.metrics.hit_at_1 : 0;
  const bNdcg = a2 ? a2.metrics.ndcg_at_k : 0;
  const aNdcg = eAfter ? eAfter.metrics.ndcg_at_k : 0;
  const bP95 = a2 ? a2.metrics.latency_p95_ms : 0;
  const aP95 = eAfter ? eAfter.metrics.latency_p95_ms : 0;

  const cards = [
    {
      accent: "#0EA5E9",
      label: "端到端 Hit@1 跃迁（Before → After）",
      value: `${pct(bHit1)} → ${pct(aHit1)}`,
      sub: `净提升 ${(e2e.hit_at_1 >= 0 ? "+" : "") + ((e2e.hit_at_1 || 0) * 100).toFixed(1)}% · Hit@3 ${pct(a2 && a2.metrics.hit_at_3)} → ${pct(eAfter && eAfter.metrics.hit_at_3)}`,
    },
    {
      accent: "#10B981",
      label: `端到端 NDCG@${ds.top_k} / MRR`,
      value: `${pct(bNdcg)} → ${pct(aNdcg)}`,
      sub: `NDCG ${(e2e.ndcg_at_k >= 0 ? "+" : "") + ((e2e.ndcg_at_k || 0) * 100).toFixed(1)}% · MRR ${pct(a2 && a2.metrics.mrr)} → ${pct(eAfter && eAfter.metrics.mrr)}`,
    },
    {
      accent: "#8B5CF6",
      label: "Embedding 统一 + 最优分片",
      value: attr.best_chunking_strategy || "—",
      sub: `BGE-M3 裸向量 Hit@3 ${(emb.hit_at_3 >= 0 ? "+" : "") + ((emb.hit_at_3 || 0) * 100).toFixed(1)}% · NDCG ${(emb.ndcg_at_k >= 0 ? "+" : "") + ((emb.ndcg_at_k || 0) * 100).toFixed(1)}%`,
    },
    {
      accent: "#F59E0B",
      label: "Stage 3 重排 P95 延迟 / 成本",
      value: `${Number(bP95).toFixed(0)}ms → ${Number(aP95).toFixed(0)}ms`,
      sub: `BGE-Reranker 总估算成本 $${Number((eAfter && eAfter.metrics.total_cost_usd) || 0).toFixed(5)}`,
    },
  ];
  document.getElementById("kpiGrid").innerHTML = cards
    .map((c) => `<div class="kpi-card" style="--accent:${c.accent}"><div class="kpi-label">${esc(c.label)}</div><div class="kpi-value">${esc(c.value)}</div><div class="kpi-sub">${esc(c.sub)}</div></div>`)
    .join("");
}

function renderAttribution(ds) {
  const a = ds.attribution || {};
  const emb = a.embedding_gain_vs_minilm || {};
  const chk = a.chunking_gain_vs_baseline500 || {};
  const rw = a.rewrite_gain_vs_legacy || {};
  const e2e = a.end_to_end_gain_before_vs_after || {};

  const blocks = [
    {
      title: "G · Embedding 统一（MiniLM → BGE-M3）",
      items: [deltaSpan("Hit@1", emb.hit_at_1), deltaSpan("Hit@3", emb.hit_at_3), deltaSpan("NDCG", emb.ndcg_at_k)],
    },
    {
      title: `B/C/D · 分片优化（vs 500硬切 → ${a.best_chunking_strategy || ""}）`,
      items: [deltaSpan("Hit@1", chk.hit_at_1), deltaSpan("Hit@3", chk.hit_at_3), deltaSpan("NDCG", chk.ndcg_at_k)],
    },
    {
      title: "F · 三视角异构改写（vs 旧同质改写）",
      items: [deltaSpan("Recall@All", rw.recall_all), deltaSpan("Hit@5", rw.hit_at_5), deltaSpan("MRR", rw.mrr)],
    },
    {
      title: "E★ · 端到端闭环净收益（vs Step 2 基线）",
      items: [deltaSpan("Hit@1", e2e.hit_at_1), deltaSpan("Hit@3", e2e.hit_at_3), deltaSpan("NDCG", e2e.ndcg_at_k)],
    },
  ];

  document.getElementById("attrGrid").innerHTML = blocks
    .map((b) => `<div class="attr-card"><div class="attr-title">${esc(b.title)}</div><div class="attr-deltas">${b.items.join("")}</div></div>`)
    .join("");
}

function renderGroupedChart(ds) {
  const rows = ds.strategies || [];
  document.getElementById("barSubtitle").textContent = `${ds.suite_name} · 共 ${rows.length} 组对照策略`;
  document.getElementById("metricLegend").innerHTML = METRIC_SERIES
    .map((m) => `<span class="legend-item"><span class="legend-dot" style="background:${m.color}"></span>${esc(m.label)}</span>`)
    .join("");

  const width = Math.max(960, rows.length * 105 + 80);
  const height = 310;
  const padL = 46, padR = 20, padT = 24, padB = 56;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const groupW = plotW / Math.max(1, rows.length);
  const gap = 3;
  const barW = Math.min(18, (groupW - 18 - gap * (METRIC_SERIES.length - 1)) / METRIC_SERIES.length);

  let svg = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">`;
  for (let i = 0; i <= 5; i++) {
    const val = i * 0.2;
    const y = padT + plotH * (1 - val);
    svg += `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="#E2E8F0" stroke-dasharray="${i === 0 ? "" : "4 4"}" />`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748B">${Math.round(val * 100)}%</text>`;
  }

  rows.forEach((row, gi) => {
    const gx = padL + gi * groupW;
    const totalW = METRIC_SERIES.length * barW + (METRIC_SERIES.length - 1) * gap;
    const startX = gx + (groupW - totalW) / 2;
    METRIC_SERIES.forEach((m, mi) => {
      const v = Math.max(0, Math.min(1, Number((row.metrics && row.metrics[m.key]) || 0)));
      const bh = v * plotH;
      const x = startX + mi * (barW + gap);
      const y = padT + plotH - bh;
      svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${m.color}" opacity="0.9">
        <title>${esc(row.name)} · ${m.label}: ${pct(v)}</title>
      </rect>`;
    });
    const shortTag = row.code + " " + (row.key.replace(/_raw|_rewrite|_rerank/g, "").split("_").slice(1).join("_") || row.key);
    svg += `<text x="${(gx + groupW / 2).toFixed(1)}" y="${height - 32}" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">${esc(row.code)}</text>`;
    svg += `<text x="${(gx + groupW / 2).toFixed(1)}" y="${height - 16}" text-anchor="middle" font-size="10" fill="#64748B">${esc(row.key.slice(0, 14))}</text>`;
  });

  svg += `</svg>`;
  document.getElementById("ablationBarChart").innerHTML = svg;
}

function renderScatterChart(ds) {
  const rows = ds.strategies || [];
  const width = 540, height = 310, padL = 52, padR = 26, padT = 24, padB = 46;
  const plotW = width - padL - padR, plotH = height - padT - padB;
  const maxLat = Math.max(500, ...rows.map((r) => Number((r.metrics && r.metrics.latency_p95_ms) || 0))) * 1.1;

  let svg = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">`;
  for (let i = 0; i <= 5; i++) {
    const v = i * 0.2;
    const y = padT + plotH * (1 - v);
    svg += `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="#E2E8F0" stroke-dasharray="4 4" />`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748B">${Math.round(v * 100)}%</text>`;
  }
  for (let j = 0; j <= 4; j++) {
    const lx = padL + (plotW * j) / 4;
    const lv = (maxLat * j) / 4;
    svg += `<line x1="${lx}" y1="${padT}" x2="${lx}" y2="${padT + plotH}" stroke="#F1F5F9" />`;
    svg += `<text x="${lx}" y="${height - 16}" text-anchor="middle" font-size="10.5" fill="#64748B">${lv.toFixed(0)}ms</text>`;
  }

  const groupColors = { baseline: "#64748B", embedding: "#0EA5E9", chunking: "#8B5CF6", rewrite: "#F59E0B", rerank: "#10B981" };
  rows.forEach((r) => {
    const lat = Number((r.metrics && r.metrics.latency_p95_ms) || 0);
    const ndcg = Number((r.metrics && r.metrics.ndcg_at_k) || 0);
    const x = padL + (lat / maxLat) * plotW;
    const y = padT + plotH * (1 - Math.max(0, Math.min(1, ndcg)));
    const isStar = r.key === "E_bge_rerank";
    const color = isStar ? "#059669" : (groupColors[r.group] || "#6366F1");
    svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isStar ? 8 : 5.5}" fill="${color}" stroke="#fff" stroke-width="1.5">
      <title>${esc(r.name)} | P95=${lat.toFixed(0)}ms | NDCG=${pct(ndcg)}</title>
    </circle>`;
    svg += `<text x="${(x + 8).toFixed(1)}" y="${(y + 3).toFixed(1)}" font-size="10.5" font-weight="${isStar ? "800" : "600"}" fill="#0F172A">${esc(r.code)}</text>`;
  });
  svg += `</svg>`;
  document.getElementById("tradeoffScatter").innerHTML = svg;
}

function renderStrategyTable(ds) {
  const rows = ds.strategies || [];
  const head = `<thead><tr>
    <th>策略</th><th>Hit@1</th><th>Hit@3</th><th>Hit@5</th><th>Recall@All</th><th>MRR</th><th>NDCG@${ds.top_k}</th><th>P95(ms)</th><th>成本($)</th>
  </tr></thead>`;
  const body = `<tbody>${rows.map((r) => {
    const m = r.metrics || {};
    const isStar = r.key === "E_bge_rerank";
    return `<tr class="${isStar ? "row-highlight" : ""}">
      <td title="${esc(r.description)}"><span class="code-badge ${isStar ? "winner" : ""}">${esc(r.code)}</span>${esc(r.name.replace(/^实验 [A-Z0-9★]+ · /, ""))}</td>
      <td>${pct(m.hit_at_1)}</td><td>${pct(m.hit_at_3)}</td><td>${pct(m.hit_at_5)}</td>
      <td>${pct(m.recall_all)}</td><td>${pct(m.mrr)}</td><td><strong>${pct(m.ndcg_at_k)}</strong></td>
      <td>${Number(m.latency_p95_ms || 0).toFixed(0)}</td><td>$${Number(m.total_cost_usd || 0).toFixed(4)}</td>
    </tr>`;
  }).join("")}</tbody>`;
  document.getElementById("strategyTable").innerHTML = head + body;
}

function renderSavedStageTabs(ds) {
  const saved = ds.saved_cases || {};
  const keys = Object.keys(SAVED_STAGE_LABELS).filter((k) => k in saved);
  if (!keys.includes(CURRENT_SAVED_STAGE) && keys.length) CURRENT_SAVED_STAGE = keys[0];
  document.getElementById("savedStageTabs").innerHTML = keys
    .map((k) => `<button class="chip-btn ${k === CURRENT_SAVED_STAGE ? "active" : ""}" onclick="switchSavedStage('${esc(k)}')">${esc(SAVED_STAGE_LABELS[k])} (${(saved[k] || []).length})</button>`)
    .join("");
}

function switchSavedStage(k) {
  CURRENT_SAVED_STAGE = k;
  SELECTED_CASE_ID = null;
  renderSavedStageTabs(activeDs());
  renderSavedCaseList();
}

function renderSavedCaseList() {
  const ds = activeDs();
  const list = ((ds && ds.saved_cases && ds.saved_cases[CURRENT_SAVED_STAGE]) || []);
  const q = (document.getElementById("savedSearch").value || "").trim().toLowerCase();
  const filtered = q
    ? list.filter((c) => c.case_id.toLowerCase().includes(q) || c.query.toLowerCase().includes(q) || (c.expected_titles || []).join(" ").toLowerCase().includes(q))
    : list;

  const listEl = document.getElementById("savedCaseList");
  if (!filtered.length) {
    listEl.innerHTML = `<div class="empty-state">该阶段暂无匹配救回样本</div>`;
    document.getElementById("savedCaseDetail").innerHTML = `<div class="empty-state">请选择左侧题目查看 Before vs After 详情</div>`;
    return;
  }
  if (!SELECTED_CASE_ID || !filtered.some((c) => c.case_id === SELECTED_CASE_ID)) {
    SELECTED_CASE_ID = filtered[0].case_id;
  }
  listEl.innerHTML = filtered
    .map((c) => `<div class="case-item ${c.case_id === SELECTED_CASE_ID ? "active" : ""}" onclick="selectSavedCase('${esc(c.case_id)}')">
      <div class="case-id-row"><span>${esc(c.case_id)}</span><span style="color:#059669;">MRR ${pct(c.before_metrics.mrr)} → ${pct(c.after_metrics.mrr)}</span></div>
      <div class="case-q">${esc(c.query)}</div>
    </div>`)
    .join("");

  const cur = filtered.find((c) => c.case_id === SELECTED_CASE_ID) || filtered[0];
  renderSavedDetail(cur);
}

function selectSavedCase(cid) {
  SELECTED_CASE_ID = cid;
  renderSavedCaseList();
}

function renderDocBoxes(docs) {
  if (!docs || !docs.length) return `<div class="empty-state">无命中文档</div>`;
  return docs
    .map((d, i) => `<div class="doc-box">
      <div class="doc-box-title">#${i + 1} ${esc(d.title || "(无标题)")} · score=${d.rerank_score != null ? d.rerank_score : (d.vector_score != null ? d.vector_score : "—")}</div>
      <div class="doc-box-snippet">${esc(d.snippet || "")}</div>
    </div>`)
    .join("");
}

function renderSavedDetail(c) {
  const persp = c.perspectives || {};
  const perspHtml = Object.keys(persp).length
    ? `<div class="persp-box"><strong>🔍 三视角异构改写子查询：</strong><br/>
        ${Object.entries(persp).map(([k, v]) => `<div>• <code>${esc(k)}</code>: ${esc(v)}</div>`).join("")}
      </div>`
    : "";

  document.getElementById("savedCaseDetail").innerHTML = `
    <div>
      <div style="font-size:15px;font-weight:800;">${esc(c.case_id)} · ${esc(c.query)}</div>
      <div style="font-size:12.5px;color:#475569;margin-top:4px;">
        期望文档: <strong>${esc((c.expected_titles || []).join(", "))}</strong>
        ${(c.expected_chunk_keywords || []).length ? ` · 段落关键词: <code>${esc(c.expected_chunk_keywords.join(" / "))}</code>` : ""}
      </div>
      <div style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap;">
        <span class="delta-pill delta-zero">Before: Hit@1=${pct(c.before_metrics.hit_at_1)} Hit@3=${pct(c.before_metrics.hit_at_3)} MRR=${pct(c.before_metrics.mrr)}</span>
        <span class="delta-pill delta-pos">After: Hit@1=${pct(c.after_metrics.hit_at_1)} Hit@3=${pct(c.after_metrics.hit_at_3)} MRR=${pct(c.after_metrics.mrr)}</span>
      </div>
      ${perspHtml}
      <div class="compare-cols">
        <div>
          <h4 style="margin:6px 0 8px;color:#991B1B;">Before Top-3 检索结果</h4>
          ${renderDocBoxes(c.before_top_docs)}
        </div>
        <div>
          <h4 style="margin:6px 0 8px;color:#065F46;">After Top-3 检索结果</h4>
          ${renderDocBoxes(c.after_top_docs)}
        </div>
      </div>
    </div>`;
}

function renderFooter() {
  document.getElementById("footerNote").textContent =
    `EchoMind Step 4 消融报告 · Schema ${CURRENT_REPORT.schema_version || ""} · 生成时间 ${CURRENT_REPORT.generated_at || ""} · 总耗时 ${CURRENT_REPORT.elapsed_s || 0}s`;
}

document.addEventListener("DOMContentLoaded", initPage);
