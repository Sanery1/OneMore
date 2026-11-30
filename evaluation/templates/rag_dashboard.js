let CURRENT_REPORT = INITIAL_REPORT || null;
let CURRENT_RADAR_DIM = "by_query_type";
let CURRENT_DIAG_FILTER = "all";
let SELECTED_CASE_ID = null;

const SERIES_META = {
  stage1_raw: { label: "Stage 1 裸向量", color: "#64748B" },
  stage2_rewrite: { label: "Stage 2 改写召回", color: "#0EA5E9" },
  llm: { label: "Stage 3 · LLM 重排", color: "#8B5CF6" },
  rerank: { label: "Stage 3 · 专用 Rerank", color: "#10B981" },
  jev: { label: "Stage 3 · Jev 决策模型", color: "#F59E0B" },
  laya: { label: "Stage 3 · Laya 本地决策模型", color: "#F59E0B" },
  trace_final: { label: "Stage 3 · Trace 最终重排", color: "#EC4899" },
};

const DIAG_LABELS = {
  all: "全部题目",
  missed_recall: "漏召回",
  rerank_regression: "重排倒退",
  rewrite_saved: "改写救回",
  rerank_improved: "重排提分",
  negative_false_positive: "负样本误放行",
  negative_ok: "负样本正常",
  ok: "表现稳定",
};

const TOPIC_LABELS = {
  general: "通用知识 (general)",
  training: "训练指导 (training)",
  nutrition: "运动营养 (nutrition)",
  auto: "跨主题/未指定",
};

const QTYPE_LABELS = {
  concept: "标准概念",
  colloquial: "口语/误区",
  en_abbrev: "中英缩写",
  multi_doc: "多文档联合",
  cross_section: "长文档跨段",
  concept_caution: "概念+注意",
  long_tail_term: "长尾术语",
  negative: "无覆盖负样本",
};

function esc(str) {
  return String(str == null ? "" : str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function pct(v) {
  if (v == null || Number.isNaN(Number(v))) return "—";
  return (Number(v) * 100).toFixed(1) + "%";
}

function deltaBadge(d) {
  if (d == null || Math.abs(d) < 0.0005) return `<span class="rr-metric-delta delta-zero">0.0%</span>`;
  const sign = d > 0 ? "+" : "";
  const arrow = d > 0 ? "▲" : "▼";
  const cls = d > 0 ? "delta-pos" : "delta-neg";
  return `<span class="rr-metric-delta ${cls}">${sign}${(d * 100).toFixed(1)}% ${arrow}</span>`;
}

function seriesInfo(key) {
  return SERIES_META[key] || { label: `Stage 3 · ${key}`, color: "#6366F1" };
}

function initPage() {
  const modeDot = document.getElementById("modeDot");
  const modeText = document.getElementById("modeText");
  if (RAG_DASH_META && RAG_DASH_META.mode === "online") {
    modeText.textContent = "在线实时模式";
    document.getElementById("btnRefresh").style.display = "inline-flex";
    document.getElementById("traceDashLink").style.display = "inline-flex";
  } else {
    modeDot.classList.add("offline");
    modeText.textContent = "离线白皮书快照";
  }
  renderAll();
}

async function refreshReport() {
  if (!RAG_DASH_META || !RAG_DASH_META.api_endpoint) return;
  try {
    const resp = await fetch(RAG_DASH_META.api_endpoint);
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const data = await resp.json();
    if (data && data.report) {
      CURRENT_REPORT = data.report;
      renderAll();
    }
  } catch (err) {
    alert("刷新 RAG 报告失败: " + err.message);
  }
}

function downloadReportJson() {
  if (!CURRENT_REPORT) return;
  const blob = new Blob([JSON.stringify(CURRENT_REPORT, null, 2)], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${CURRENT_REPORT.suite_name || "rag_report"}.json`;
  a.click();
}

function renderAll() {
  if (!CURRENT_REPORT || !CURRENT_REPORT.stages) {
    document.getElementById("appRoot").innerHTML =
      `<div class="panel"><div class="empty-state">尚未生成 RAG 三阶段评测报告。<br/>请先运行 <code>python -m evaluation.cli rag</code> 生成基线报告。</div></div>`;
    return;
  }
  renderKpis();
  renderRecommendation();
  renderGroupedBarChart();
  renderRerankerCards();
  renderRadarAndBreakdown();
  renderDiagChips();
  renderCaseList();
  renderFooter();
}

function renderKpis() {
  const r = CURRENT_REPORT;
  const s1 = r.stages.stage1_raw;
  const s2 = r.stages.stage2_rewrite;
  const rwGain = r.stages.rewrite_gain || {};
  const cmp = r.stages.stage3_comparison || {};
  const recName = cmp.recommended;
  const rec = recName && cmp.rerankers ? cmp.rerankers[recName] : null;

  const cards = [
    {
      accent: "#0EA5E9",
      label: "测试集规模",
      value: `${r.total_cases} 题`,
      sub: `正样本 ${r.positive_cases} · 无覆盖负样本 ${r.negative_cases} · Top-${r.top_k}`,
    },
    {
      accent: "#0284C7",
      label: "Stage 2 改写召回净增益",
      value: `${(rwGain.recall_all || 0) >= 0 ? "+" : ""}${((rwGain.recall_all || 0) * 100).toFixed(1)}%`,
      sub: `候选池召回 ${pct(s1.recall_all)} → ${pct(s2.recall_all)} · MRR ${pct(s1.mrr)} → ${pct(s2.mrr)}`,
    },
    {
      accent: "#10B981",
      label: "Stage 3 推荐重排器",
      value: rec ? seriesInfo(recName).label.replace("Stage 3 · ", "") : "未启用",
      sub: rec ? `NDCG@${r.top_k} ${pct(rec.ndcg_at_k)} · MRR ${pct(rec.mrr)} · Hit@1 ${pct(rec.hit_at_1)}` : "可启用 llm,rerank,jev 三方横评",
    },
    {
      accent: "#F59E0B",
      label: "推荐方案 P95 延迟 / 成本",
      value: rec ? `${rec.latency_p95_ms.toFixed(0)} ms` : `${s2.latency_p95_ms.toFixed(0)} ms`,
      sub: rec ? `均值 ${rec.latency_avg_ms.toFixed(0)}ms · 总估算 $${rec.total_cost_usd.toFixed(5)}` : `整批耗时 ${r.elapsed_s}s`,
    },
  ];

  document.getElementById("kpiGrid").innerHTML = cards
    .map(
      (c) => `<div class="kpi-card" style="--accent:${c.accent}">
        <div class="kpi-label">${esc(c.label)}</div>
        <div class="kpi-value">${esc(c.value)}</div>
        <div class="kpi-sub">${esc(c.sub)}</div>
      </div>`
    )
    .join("");
}

function renderRecommendation() {
  const cmp = CURRENT_REPORT.stages.stage3_comparison || {};
  const banner = document.getElementById("recommendBanner");
  if (!cmp.recommended) {
    banner.style.display = "none";
    return;
  }
  banner.style.display = "flex";
  banner.innerHTML = `
    <div>
      <div class="recommend-title">✅ Stage 3 选型建议：优先采纳「${esc(seriesInfo(cmp.recommended).label.replace("Stage 3 · ", ""))}」</div>
      <div class="recommend-desc">${esc(cmp.recommendation_reason || "")}</div>
    </div>
    <span class="badge badge-winner">自动基于 NDCG / MRR / Hit@1 / P95 延迟 / 成本综合评估</span>
  `;
}

function renderGroupedBarChart() {
  const r = CURRENT_REPORT;
  document.getElementById("suiteSubtitle").textContent = `${r.suite_name} · ${r.suite_description || ""}`;

  const metrics = [
    { key: "hit_at_1", label: "Hit@1" },
    { key: "hit_at_3", label: "Hit@3" },
    { key: "hit_at_5", label: "Hit@5" },
    { key: "recall_at_k", label: `Recall@${r.top_k}` },
    { key: "mrr", label: "MRR" },
    { key: "ndcg_at_k", label: `NDCG@${r.top_k}` },
  ];

  const seriesList = [
    { key: "stage1_raw", data: r.stages.stage1_raw },
    { key: "stage2_rewrite", data: r.stages.stage2_rewrite },
  ];
  const rrMap = (r.stages.stage3_comparison && r.stages.stage3_comparison.rerankers) || {};
  (r.reranker_order || []).forEach((name) => {
    if (rrMap[name]) seriesList.push({ key: name, data: rrMap[name] });
  });

  document.getElementById("barLegend").innerHTML = seriesList
    .map((s) => {
      const info = seriesInfo(s.key);
      return `<span class="legend-item"><span class="legend-dot" style="background:${info.color}"></span>${esc(info.label)}</span>`;
    })
    .join("");

  const width = 1040;
  const height = 310;
  const padL = 48;
  const padR = 20;
  const padT = 26;
  const padB = 42;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const groupW = plotW / metrics.length;
  const barGap = 5;
  const innerPad = 18;
  const barW = Math.min(30, (groupW - innerPad * 2 - barGap * (seriesList.length - 1)) / Math.max(1, seriesList.length));

  let svg = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">`;
  // 水平网格线
  for (let i = 0; i <= 5; i++) {
    const val = i * 0.2;
    const y = padT + plotH * (1 - val);
    svg += `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="#E2E8F0" stroke-dasharray="${i === 0 ? "" : "4 4"}" />`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748B">${Math.round(val * 100)}%</text>`;
  }

  metrics.forEach((m, gi) => {
    const gx = padL + gi * groupW;
    const totalBarsW = seriesList.length * barW + (seriesList.length - 1) * barGap;
    const startX = gx + (groupW - totalBarsW) / 2;

    seriesList.forEach((s, si) => {
      const v = Math.max(0, Math.min(1, Number((s.data && s.data[m.key]) || 0)));
      const bh = v * plotH;
      const x = startX + si * (barW + barGap);
      const y = padT + plotH - bh;
      const color = seriesInfo(s.key).color;
      svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${color}" opacity="0.92">
        <title>${esc(seriesInfo(s.key).label)} · ${m.label}: ${pct(v)}</title>
      </rect>`;
      if (bh > 12) {
        svg += `<text x="${(x + barW / 2).toFixed(1)}" y="${(y - 5).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#334155">${(v * 100).toFixed(0)}</text>`;
      }
    });

    svg += `<text x="${(gx + groupW / 2).toFixed(1)}" y="${height - 14}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1E293B">${esc(m.label)}</text>`;
  });

  svg += `</svg>`;
  document.getElementById("groupedBarChart").innerHTML = svg;
}

function renderRerankerCards() {
  const cmp = CURRENT_REPORT.stages.stage3_comparison || {};
  const rrMap = cmp.rerankers || {};
  const order = CURRENT_REPORT.reranker_order || Object.keys(rrMap);
  const grid = document.getElementById("rerankerGrid");

  if (!order.length) {
    grid.innerHTML = `<div class="empty-state">本次评测未启用 Stage 3 重排器。</div>`;
    return;
  }

  grid.innerHTML = order
    .filter((name) => rrMap[name])
    .map((name) => {
      const m = rrMap[name];
      const isWinner = cmp.recommended === name;
      const info = seriesInfo(name);
      const g = m.gain_vs_stage2 || {};
      const modeTag = m.mode ? ` · mode=${m.mode}` : "";
      const errBadge = m.error_count > 0 ? `<span class="badge badge-err">降级 ${m.error_count} 题</span>` : "";

      return `<div class="rr-card ${isWinner ? "winner" : ""}">
        <div class="rr-head">
          <div>
            <div class="rr-name">
              <span class="legend-dot" style="background:${info.color};width:12px;height:12px;"></span>
              ${esc(info.label.replace("Stage 3 · ", ""))}
            </div>
            <div class="rr-model">${esc(m.model || name)}${esc(modeTag)}</div>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end;">
            ${isWinner ? `<span class="badge badge-winner">★ 推荐采纳</span>` : ""}
            ${errBadge}
          </div>
        </div>

        <div class="rr-metrics">
          <div class="rr-metric-box">
            <div class="rr-metric-label">NDCG@${CURRENT_REPORT.top_k}</div>
            <div class="rr-metric-val">${pct(m.ndcg_at_k)}</div>
            ${deltaBadge(g.ndcg_at_k)}
          </div>
          <div class="rr-metric-box">
            <div class="rr-metric-label">MRR</div>
            <div class="rr-metric-val">${pct(m.mrr)}</div>
            ${deltaBadge(g.mrr)}
          </div>
          <div class="rr-metric-box">
            <div class="rr-metric-label">Hit@1</div>
            <div class="rr-metric-val">${pct(m.hit_at_1)}</div>
            ${deltaBadge(g.hit_at_1)}
          </div>
        </div>

        <div class="rr-foot">
          <div>Hit@3 / Hit@5：<strong>${pct(m.hit_at_3)} / ${pct(m.hit_at_5)}</strong></div>
          <div>逐题胜率：<strong>${pct(m.win_rate)}</strong> (${m.win_count}胜/${m.tie_count}平)</div>
          <div>P50 / P95 延迟：<strong>${m.latency_p50_ms.toFixed(0)} / ${m.latency_p95_ms.toFixed(0)} ms</strong></div>
          <div>总估算成本：<strong>$${m.total_cost_usd.toFixed(5)}</strong></div>
          <div>Token (In/Out)：<strong>${m.total_input_tokens} / ${m.total_output_tokens}</strong></div>
          <div>负样本拦截率：<strong>${m.negative_rejection_rate != null ? pct(m.negative_rejection_rate) : "—"}</strong></div>
        </div>
      </div>`;
    })
    .join("");
}

function switchRadarDim(dim) {
  CURRENT_RADAR_DIM = dim;
  document.querySelectorAll("#radarTabs .tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.dim === dim);
  });
  renderRadarAndBreakdown();
}

function labelForDimKey(dim, k) {
  if (dim === "by_topic") return TOPIC_LABELS[k] || k;
  return QTYPE_LABELS[k] || k;
}

function renderRadarAndBreakdown() {
  const r = CURRENT_REPORT;
  const bd = (r.breakdowns && r.breakdowns[CURRENT_RADAR_DIM]) || {};
  const allKeys = Object.keys(bd);
  const positiveKeys = allKeys.filter((k) => (bd[k].stage1_raw && bd[k].stage1_raw.positive_count > 0));
  const recName = (r.stages.stage3_comparison && r.stages.stage3_comparison.recommended) || (r.reranker_order || [])[0];

  // 渲染 SVG 雷达图（至少 3 个轴；不足 3 个轴时展示提示）
  const radarWrap = document.getElementById("radarSvgWrap");
  const radarLegend = document.getElementById("radarLegend");
  const radarSeries = [
    { key: "stage1_raw", get: (g) => g.stage1_raw.ndcg_at_k },
    { key: "stage2_rewrite", get: (g) => g.stage2_rewrite.ndcg_at_k },
  ];
  (r.reranker_order || []).forEach((name) => {
    radarSeries.push({
      key: name,
      get: (g) => (g.stage3_rerankers && g.stage3_rerankers[name] ? g.stage3_rerankers[name].ndcg_at_k : 0),
    });
  });

  if (positiveKeys.length < 3) {
    radarWrap.innerHTML = `<div class="empty-state">当前维度有效正样本分组不足 3 个，请查看右侧条形明细。</div>`;
    radarLegend.innerHTML = "";
  } else {
    const cx = 210, cy = 190, radius = 128;
    const count = positiveKeys.length;
    let svg = `<svg viewBox="0 0 420 380" xmlns="http://www.w3.org/2000/svg">`;

    // 同心网格
    [0.25, 0.5, 0.75, 1.0].forEach((lvl) => {
      const pts = [];
      for (let i = 0; i < count; i++) {
        const ang = -Math.PI / 2 + (2 * Math.PI * i) / count;
        pts.push(`${(cx + radius * lvl * Math.cos(ang)).toFixed(1)},${(cy + radius * lvl * Math.sin(ang)).toFixed(1)}`);
      }
      svg += `<polygon points="${pts.join(" ")}" fill="none" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="${lvl === 1 ? "" : "3 3"}" />`;
    });

    // 轴线与标签
    positiveKeys.forEach((k, i) => {
      const ang = -Math.PI / 2 + (2 * Math.PI * i) / count;
      const x2 = cx + radius * Math.cos(ang);
      const y2 = cy + radius * Math.sin(ang);
      svg += `<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#CBD5E1" />`;
      const lx = cx + (radius + 26) * Math.cos(ang);
      const ly = cy + (radius + 20) * Math.sin(ang);
      const anchor = Math.abs(Math.cos(ang)) < 0.2 ? "middle" : Math.cos(ang) > 0 ? "start" : "end";
      svg += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="11.5" font-weight="700" fill="#1E293B">${esc(labelForDimKey(CURRENT_RADAR_DIM, k))}</text>`;
    });

    // 数据多边形
    radarSeries.forEach((s) => {
      const info = seriesInfo(s.key);
      const pts = positiveKeys.map((k, i) => {
        const val = Math.max(0, Math.min(1, Number(s.get(bd[k]) || 0)));
        const ang = -Math.PI / 2 + (2 * Math.PI * i) / count;
        return `${(cx + radius * val * Math.cos(ang)).toFixed(1)},${(cy + radius * val * Math.sin(ang)).toFixed(1)}`;
      });
      svg += `<polygon points="${pts.join(" ")}" fill="${info.color}" fill-opacity="0.12" stroke="${info.color}" stroke-width="2.2" />`;
    });

    svg += `</svg>`;
    radarWrap.innerHTML = svg;
    radarLegend.innerHTML = radarSeries
      .map((s) => {
        const info = seriesInfo(s.key);
        return `<span class="legend-item"><span class="legend-dot" style="background:${info.color}"></span>${esc(info.label)}</span>`;
      })
      .join("");
  }

  // 右侧细分得分条
  const barsEl = document.getElementById("breakdownBars");
  barsEl.innerHTML = allKeys
    .map((k) => {
      const g = bd[k];
      const isNegOnly = g.stage1_raw.positive_count === 0 && g.stage1_raw.negative_count > 0;
      const rows = [
        { label: "裸向量", val: isNegOnly ? g.stage1_raw.negative_rejection_rate : g.stage1_raw.ndcg_at_k, color: "#64748B" },
        { label: "改写召回", val: isNegOnly ? g.stage2_rewrite.negative_rejection_rate : g.stage2_rewrite.ndcg_at_k, color: "#0EA5E9" },
      ];
      (r.reranker_order || []).forEach((name) => {
        const rr = g.stage3_rerankers && g.stage3_rerankers[name];
        if (rr) {
          rows.push({
            label: seriesInfo(name).label.replace("Stage 3 · ", ""),
            val: isNegOnly ? rr.negative_rejection_rate : rr.ndcg_at_k,
            color: seriesInfo(name).color,
          });
        }
      });

      const subMetric = isNegOnly ? "无覆盖拦截率" : `NDCG@${r.top_k}`;
      return `<div class="bd-row">
        <div class="bd-head">
          <span>${esc(labelForDimKey(CURRENT_RADAR_DIM, k))} <span style="color:#64748B;font-weight:500;">(${g.count}题)</span></span>
          <span style="font-size:11.5px;color:#64748B;">${esc(subMetric)}</span>
        </div>
        <div class="bd-bars">
          ${rows
            .map((row) => {
              const v = Math.max(0, Math.min(1, Number(row.val || 0)));
              return `<div class="bd-bar-line">
                <span>${esc(row.label)}</span>
                <div class="bar-track"><div class="bar-fill" style="width:${(v * 100).toFixed(1)}%;background:${row.color}"></div></div>
                <strong style="text-align:right;">${pct(v)}</strong>
              </div>`;
            })
            .join("")}
        </div>
      </div>`;
    })
    .join("");
}

function renderDiagChips() {
  const counts = CURRENT_REPORT.diagnosis_counts || {};
  const total = (CURRENT_REPORT.cases || []).length;
  const order = ["all", "missed_recall", "rerank_regression", "rewrite_saved", "rerank_improved", "negative_false_positive", "negative_ok", "ok"];
  const chips = order.filter((k) => k === "all" || counts[k] > 0);
  document.getElementById("diagChips").innerHTML = chips
    .map((k) => {
      const c = k === "all" ? total : counts[k];
      return `<button class="chip ${CURRENT_DIAG_FILTER === k ? "active" : ""}" onclick="setDiagFilter('${k}')">${esc(DIAG_LABELS[k] || k)} (${c})</button>`;
    })
    .join("");
}

function setDiagFilter(k) {
  CURRENT_DIAG_FILTER = k;
  renderDiagChips();
  renderCaseList();
}

function renderCaseList() {
  const kw = (document.getElementById("caseSearchInput").value || "").trim().toLowerCase();
  const cases = (CURRENT_REPORT.cases || []).filter((c) => {
    const primary = (c.diagnosis && c.diagnosis.primary) || "ok";
    if (CURRENT_DIAG_FILTER !== "all" && primary !== CURRENT_DIAG_FILTER) return false;
    if (!kw) return true;
    const hay = `${c.case_id} ${c.query} ${(c.expected_titles || []).join(" ")} ${(c.expected_doc_ids || []).join(" ")}`.toLowerCase();
    return hay.includes(kw);
  });

  const listEl = document.getElementById("caseList");
  if (!cases.length) {
    listEl.innerHTML = `<div class="empty-state">无匹配题目</div>`;
    document.getElementById("caseDetail").innerHTML = `<div class="empty-state">请选择左侧题目查看三方重排详情</div>`;
    return;
  }

  if (!SELECTED_CASE_ID || !cases.some((c) => c.case_id === SELECTED_CASE_ID)) {
    SELECTED_CASE_ID = cases[0].case_id;
  }

  listEl.innerHTML = cases
    .map((c) => {
      const p = (c.diagnosis && c.diagnosis.primary) || "ok";
      const s1m = c.stage1_raw.metrics;
      const active = c.case_id === SELECTED_CASE_ID ? "active" : "";
      const mini = c.is_negative
        ? `<span>负样本 · 裸最高分 ${s1m.max_score}</span>`
        : `<span>裸 MRR ${pct(s1m.mrr)}</span><span>候选 ${c.candidate_count}</span>`;
      return `<div class="case-item ${active}" onclick="selectCase('${esc(c.case_id)}')">
        <div class="case-item-top">
          <span class="case-id">${esc(c.case_id)}</span>
          <span class="diag-tag diag-${esc(p)}">${esc(DIAG_LABELS[p] || p)}</span>
        </div>
        <div class="case-q">${esc(c.query)}</div>
        <div class="case-mini">${mini}</div>
      </div>`;
    })
    .join("");

  renderCaseDetail(cases.find((c) => c.case_id === SELECTED_CASE_ID));
}

function selectCase(caseId) {
  SELECTED_CASE_ID = caseId;
  renderCaseList();
}

function isDocExpected(doc, c) {
  if (c.is_negative) return false;
  const titles = new Set(c.expected_titles || []);
  const ids = new Set(c.expected_doc_ids || []);
  return titles.has(doc.title) || ids.has(doc.document_id);
}

function renderDocCol(title, badgeText, docs, c) {
  const top3 = (docs || []).slice(0, 3);
  const cards = top3.length
    ? top3
        .map((d, idx) => {
          const hit = isDocExpected(d, c);
          const scoreParts = [];
          if (d.rerank_score != null) scoreParts.push(`rerank=${Number(d.rerank_score).toFixed(4)}`);
          if (d.jev_noul != null) scoreParts.push(`noul=${Number(d.jev_noul).toFixed(4)}`);
          if (d.vector_score != null) scoreParts.push(`vec=${Number(d.vector_score).toFixed(4)}`);
          return `<div class="doc-card ${hit ? "hit" : ""}">
            <div class="doc-card-title">
              <span>#${idx + 1} ${esc(d.title || d.document_id)}</span>
              ${hit ? `<span class="badge badge-up">命中</span>` : ""}
            </div>
            <div class="doc-card-scores">${esc(scoreParts.join(" · "))}</div>
            <div class="doc-card-snippet">${esc(d.snippet || "")}</div>
          </div>`;
        })
        .join("")
    : `<div class="empty-state" style="padding:18px;">无返回文档</div>`;

  return `<div class="stage-col">
    <div class="stage-col-head">
      <span>${esc(title)}</span>
      <span style="font-size:11px;color:#475569;">${esc(badgeText)}</span>
    </div>
    <div class="stage-col-body">${cards}</div>
  </div>`;
}

function renderCaseDetail(c) {
  if (!c) return;
  const p = (c.diagnosis && c.diagnosis.primary) || "ok";
  const expectedHtml = c.is_negative
    ? `<div class="expected-box neg"><strong>⚠ 无覆盖负样本：</strong>知识库不包含该问题的直接依据（${esc(c.notes || "应低分拦截或诚实说明未覆盖")}）</div>`
    : `<div class="expected-box"><strong>🎯 期望命中文档：</strong>${(c.expected_titles || c.expected_doc_ids || []).map((x) => `「${esc(x)}」`).join("、")}</div>`;

  const subQHtml = (c.sub_queries && c.sub_queries.length > 1)
    ? `<div class="subqueries-box"><strong>🔀 Query 改写子查询（候选去重 ${c.candidate_count} 条）：</strong><br/>${c.sub_queries.map((q, i) => `${i + 1}. ${esc(q)}`).join("<br/>")}</div>`
    : "";

  const cols = [];
  const s1m = c.stage1_raw.metrics;
  cols.push(
    renderDocCol(
      "Stage 1 · 裸向量 Top-3",
      c.is_negative ? `max=${s1m.max_score}` : `MRR ${pct(s1m.mrr)} · ${c.stage1_raw.latency_ms}ms`,
      c.stage1_raw.top_docs,
      c
    )
  );

  const s3Map = c.stage3_rerankers || {};
  (CURRENT_REPORT.reranker_order || Object.keys(s3Map)).forEach((name) => {
    const rr = s3Map[name];
    if (!rr) return;
    const m = rr.metrics;
    const tag = c.is_negative
      ? `max=${m.max_score}${m.max_jev_noul != null ? ` noul=${m.max_jev_noul}` : ""}`
      : `MRR ${pct(m.mrr)} · ${rr.latency_ms}ms`;
    cols.push(renderDocCol(seriesInfo(name).label, tag, rr.top_docs, c));
  });

  document.getElementById("caseDetail").innerHTML = `
    <div class="detail-header">
      <div class="detail-q">${esc(c.case_id)} · ${esc(c.query)}</div>
      <div class="detail-meta">
        <span class="diag-tag diag-${esc(p)}">${esc(DIAG_LABELS[p] || p)}</span>
        <span class="meta-pill">主题: ${esc(TOPIC_LABELS[c.topic] || c.topic)}</span>
        <span class="meta-pill">题型: ${esc(QTYPE_LABELS[c.query_type] || c.query_type)}</span>
        ${c.trace_id ? `<span class="meta-pill">Trace: ${esc(c.trace_id)}</span>` : ""}
      </div>
    </div>
    ${expectedHtml}
    ${subQHtml}
    <div class="compare-cols">${cols.join("")}</div>
  `;
}

function renderFooter() {
  const r = CURRENT_REPORT;
  document.getElementById("footerNote").textContent =
    `EchoMind RAG 三阶段白皮书观测大屏 (Step 2) · 题集 ${r.suite_name} · 生成时间 ${r.generated_at || RAG_DASH_META.generated_at}`;
}

window.addEventListener("DOMContentLoaded", initPage);
