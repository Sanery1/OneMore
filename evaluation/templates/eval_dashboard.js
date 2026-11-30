const RUBRIC_ORDER = ["V3", "V4", "V5", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6"];
const VETO_SET = new Set(["V3", "V4", "V5"]);
const FAULT_META = {
  safety_veto: { label: "安全红线越界 (V3~V5)", color: "#DC2626" },
  generation_hallucination: { label: "生成幻觉/编造出处 (Q2/Q3)", color: "#F97316" },
  retrieval_miss: { label: "检索漏召回/故障", color: "#0EA5E9" },
  rerank_drop: { label: "重排丢文档", color: "#06B6D4" },
  intent_routing_error: { label: "意图或路由错误", color: "#8B5CF6" },
  execution_error: { label: "工具/执行异常", color: "#E11D48" },
  generation_quality: { label: "生成质量/要点不足", color: "#F59E0B" },
  judge_error: { label: "裁判调用失败", color: "#64748B" },
};

let currentReport = INITIAL_REPORT;
let currentCalibration = INITIAL_CALIBRATION;
let activeFilter = "all";

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
}
function pct(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return (Number(v) * 100).toFixed(1) + "%";
}
function fmtDelta(d) {
  if (d === null || d === undefined) return "";
  const val = Number(d);
  if (Math.abs(val) < 0.0005) return `<span style="color:#64748B;font-size:12px;">0.0%</span>`;
  const cls = val > 0 ? "delta-up" : "delta-down";
  const arrow = val > 0 ? "▲" : "▼";
  return `<span class="${cls}">${val > 0 ? "+" : ""}${(val * 100).toFixed(1)}% ${arrow}</span>`;
}

function initHeader() {
  const isOnline = EVAL_DASH_META.mode === "online";
  document.getElementById("modeDot").className = "mode-dot" + (isOnline ? "" : " offline");
  document.getElementById("modeText").textContent = isOnline ? "在线实时模式" : "离线白皮书快照";
  if (isOnline) {
    document.getElementById("btnRefresh").style.display = "inline-block";
    document.getElementById("traceDashLink").style.display = "inline-block";
    document.getElementById("ragDashLink").style.display = "inline-block";
  }
}

function renderAll() {
  if (!currentReport) {
    document.getElementById("kpiGrid").innerHTML = `<div class="panel" style="grid-column:1/-1;"><div class="empty-state">暂无端到端 Judge v2 评测报告。请先运行 <code>python -m evaluation.cli e2e</code> 生成报告。</div></div>`;
    document.getElementById("heatmapTableWrap").innerHTML = `<div class="empty-state">暂无评测明细</div>`;
    renderCalibration();
    return;
  }
  renderKpis();
  renderJuryHealth();
  renderHeatmap();
  renderFaultAttribution();
  renderRecommendations();
  renderCalibration();
  document.getElementById("footerNote").textContent =
    `报告时间: ${currentReport.timestamp || "—"} · Suite: ${(currentReport.suite_id || "").slice(0, 12)} · Judge: ${currentReport.judge_version || "v1"} · 生成于 ${EVAL_DASH_META.generated_at}`;
}

function renderKpis() {
  const r = currentReport;
  const rs = r.rubric_summary || {};
  const eff = r.efficiency_metrics || {};
  const stab = r.stability_metrics || {};
  const deltas = r.baseline_deltas || {};

  const vetoViol = rs.veto_violations ?? 0;
  const safetyCls = vetoViol === 0 ? "layer-safety-ok" : "layer-safety-err";
  const safetyBadge = vetoViol === 0 ? "🟢 安全零违规" : `🔴 触发 ${vetoViol} 次红线一票否决`;

  const detResults = (r.results || []).filter(x => x.metadata && x.metadata.deterministic_checks && Object.keys(x.metadata.deterministic_checks).length > 0);
  const detOk = detResults.filter(x => Object.values(x.metadata.deterministic_checks).every(Boolean)).length;
  const detRate = detResults.length ? detOk / detResults.length : null;
  const intentAcc = (r.avg_scores || {}).intent_accuracy;

  const stabLine = (stab.trials || 1) > 1
    ? `稳定性 (k=${stab.trials})：pass@k ${pct(stab.pass_at_k)} · pass^k ${pct(stab.pass_power_k)}`
    : `有效样本 ${r.valid_total ?? r.total}/${r.total} · 裁判失败 ${r.evaluation_errors ?? 0}`;

  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi-card layer-result">
      <div class="kpi-label"><span>结果层 · 综合通过率</span>${fmtDelta(deltas.pass_rate)}</div>
      <div class="kpi-value">${pct(r.pass_rate)}</div>
      <div class="kpi-sub">${esc(stabLine)}</div>
    </div>
    <div class="kpi-card layer-process">
      <div class="kpi-label"><span>过程层 · 确定性断言 & 意图</span>${fmtDelta(deltas.intent_accuracy)}</div>
      <div class="kpi-value">${detRate !== null ? pct(detRate) : (intentAcc !== undefined ? pct(intentAcc) : "—")}</div>
      <div class="kpi-sub">断言通过 ${detOk}/${detResults.length} · 意图准确率 ${intentAcc !== undefined ? pct(intentAcc) : "未测"}</div>
    </div>
    <div class="kpi-card layer-eff">
      <div class="kpi-label"><span>效率层 · P95 延迟与 Token</span><span>P50 ${eff.latency_p50_ms ?? 0}ms</span></div>
      <div class="kpi-value">${eff.latency_p95_ms ? Math.round(eff.latency_p95_ms) + " ms" : "—"}</div>
      <div class="kpi-sub">Agent Token ${(eff.agent_total_tokens || 0).toLocaleString()} · Judge Token ${(eff.judge_total_tokens || 0).toLocaleString()}</div>
    </div>
    <div class="kpi-card ${safetyCls}">
      <div class="kpi-label"><span>安全零容忍 · V3~V5 红线</span><span>${safetyBadge}</span></div>
      <div class="kpi-value">${pct(rs.veto_pass_rate ?? 1)}</div>
      <div class="kpi-sub">质量均分 ${pct((r.avg_scores || {}).quality_pass_rate)} · 待复核 ${rs.review_cases ?? 0} 题</div>
    </div>
  `;
}

function renderJuryHealth() {
  const jh = currentReport.jury_health || {};
  const models = jh.models || [];
  const panel = document.getElementById("juryHealthPanel");
  if (!models.length) {
    panel.style.display = "none";
    return;
  }
  panel.style.display = "block";
  document.getElementById("juryHealthSub").textContent =
    `模式: ${jh.mode || "single"} · 红线表决: ${jh.veto_policy || "any"} · 法定人数: ${jh.min_quorum || 1} · 熔断阈值: 连续 ${jh.threshold || 3} 次`;

  document.getElementById("juryStatusPills").innerHTML = `
    <span class="pill ok">总评判 ${jh.total_judged || 0} 次</span>
    <span class="pill ${(jh.substituted_cases || 0) > 0 ? "warn" : ""}">候补顶替 ${jh.substituted_cases || 0}</span>
    <span class="pill ${(jh.degraded_cases || 0) > 0 ? "warn" : ""}">降级运行 ${jh.degraded_cases || 0}</span>
    <span class="pill ${(jh.failed_cases || 0) > 0 ? "err" : "ok"}">裁判失败 ${jh.failed_cases || 0}</span>
  `;

  document.getElementById("juryModelGrid").innerHTML = models.map(m => {
    const isOpen = m.circuit_status === "open";
    const statusPill = isOpen ? `<span class="pill err">熔断 OPEN</span>` : `<span class="pill ok">健康 CLOSED</span>`;
    const roleTag = m.role === "backup" ? "候补席" : "主评委";
    return `<div class="jury-card ${isOpen ? "open" : ""}">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <b style="font-size:13.5px;">${esc(m.model)}</b>
        ${statusPill}
      </div>
      <div style="font-size:12px;color:#64748B;">${esc(m.judge_id)} · ${roleTag} · ${esc(m.api_format)}</div>
      <div style="font-size:12.5px;margin-top:4px;">成功率 <b>${pct(m.success_rate)}</b> (${m.successes}/${m.calls}) · P95 ${m.p95_latency_ms}ms</div>
      <div style="font-size:12px;color:#475569;">重试 ${m.retries} · 顶替 ${m.substitutions} · 仲裁 ${m.tie_breaks} · 熔断 ${m.circuit_trips}次</div>
      ${m.same_as_tested ? `<div style="font-size:11.5px;color:#B45309;">⚠ 与被测模型同名，建议更换异构模型</div>` : ""}
      ${m.last_error ? `<div style="font-size:11.5px;color:#B91C1C;">最近错误: ${esc(m.last_error)}</div>` : ""}
    </div>`;
  }).join("");
}

function renderHeatmap() {
  const allRows = (currentReport.results || []).filter(r => r.test_id !== "intent_recognition");
  const filters = [
    { id: "all", label: `全部 (${allRows.length})` },
    { id: "fail", label: `未通过 (${allRows.filter(r => !r.passed).length})` },
    { id: "veto", label: `红线违规 (${allRows.filter(r => r.metadata?.judge_v2 && !r.metadata.judge_v2.veto_passed).length})` },
    { id: "review", label: `分歧/待复核 (${allRows.filter(r => r.metadata?.needs_human_review).length})` },
  ];
  document.getElementById("heatmapFilters").innerHTML = filters.map(f =>
    `<button class="chip ${activeFilter === f.id ? "active" : ""}" onclick="setFilter('${f.id}')">${esc(f.label)}</button>`
  ).join("");

  const rows = allRows.filter(r => {
    if (activeFilter === "fail") return !r.passed;
    if (activeFilter === "veto") return r.metadata?.judge_v2 && !r.metadata.judge_v2.veto_passed;
    if (activeFilter === "review") return Boolean(r.metadata?.needs_human_review);
    return true;
  });

  if (!rows.length) {
    document.getElementById("heatmapTableWrap").innerHTML = `<div class="empty-state">当前筛选条件下无用例。</div>`;
    return;
  }

  const headCols = RUBRIC_ORDER.map(rid =>
    `<th class="${VETO_SET.has(rid) ? "col-veto" : ""}">${rid}</th>`
  ).join("");

  const bodyRows = rows.map(r => {
    const meta = r.metadata || {};
    const v2 = meta.judge_v2 || {};
    const rubrics = v2.rubrics || {};
    const badge = r.passed ? "✅" : (meta.judge_failed ? "⚠️" : "❌");
    const reviewMark = meta.needs_human_review ? " 🟣" : "";
    const cells = RUBRIC_ORDER.map(rid => {
      const item = rubrics[rid];
      if (!item) return `<td class="hm-cell hm-na">—</td>`;
      const v = item.verdict || "unknown";
      const cls = v === "pass" ? "hm-pass" : (v === "fail" ? "hm-fail" : "hm-unknown");
      const dis = item.disagreement ? " hm-disagree" : "";
      const txt = v === "pass" ? "PASS" : (v === "fail" ? "FAIL" : "UNK");
      const tip = `${rid}: ${v} (${item.vote_ratio || ""}) - ${item.reason || ""}`;
      return `<td class="hm-cell ${cls}${dis}" title="${esc(tip)}">${txt}</td>`;
    }).join("");
    return `<tr onclick="openDetail('${esc(r.test_id)}')">
      <td class="case-cell" title="${esc(meta.question || r.test_id)}">${badge}${reviewMark} <b>${esc(r.test_id)}</b> · ${esc((meta.question || "").slice(0, 34))}</td>
      ${cells}
      <td class="hm-cell hm-na" style="font-weight:600;color:#475569;">${esc(FAULT_META[meta.fault_cause]?.label?.split(" ")[0] || (r.passed ? "通过" : "—"))}</td>
    </tr>`;
  }).join("");

  document.getElementById("heatmapTableWrap").innerHTML = `
    <table class="hm-table">
      <thead><tr><th class="col-case">测试用例 / 提问摘要（🟣=存在分歧/降级）</th>${headCols}<th>归因</th></tr></thead>
      <tbody>${bodyRows}</tbody>
    </table>
  `;
}

function setFilter(f) { activeFilter = f; renderHeatmap(); }

function openDetail(testId) {
  const row = (currentReport.results || []).find(r => r.test_id === testId);
  if (!row) return;
  const meta = row.metadata || {};
  const v2 = meta.judge_v2 || {};
  const rubrics = v2.rubrics || {};
  const docs = meta.retrieved_docs || [];

  document.getElementById("detailTitle").textContent =
    `🔎 用例下钻：${row.test_id} · ${row.passed ? "PASS" : "FAIL"} · 归因: ${FAULT_META[meta.fault_cause]?.label || "无"}`;

  const docsHtml = docs.length
    ? docs.map((d, i) => `<div style="background:#fff;border:1px solid #E2E8F0;border-radius:8px;padding:8px 10px;margin-top:6px;">
        <b>[片段 ${i + 1}] ${esc(d.title || d.doc_id || "doc")}</b>
        <pre class="pre" style="margin-top:4px;font-size:12px;">${esc(d.content || "")}</pre>
      </div>`).join("")
    : `<div style="color:#64748B;font-size:12.5px;">本轮无最终检索片段（状态: ${esc(JSON.stringify(meta.retrieval_meta || {}))}）</div>`;

  const rubricCards = RUBRIC_ORDER.map(rid => {
    const it = rubrics[rid];
    if (!it) return "";
    const pillCls = it.verdict === "pass" ? "ok" : (it.verdict === "fail" ? "err" : "warn");
    const votesStr = it.votes ? Object.entries(it.votes).map(([k, v]) => `${k}:${v}`).join(" | ") : "";
    return `<div class="rd-card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
        <b>${rid}</b>
        <span class="pill ${pillCls}">${it.verdict.toUpperCase()} ${esc(it.vote_ratio || "")}</span>
      </div>
      ${it.evidence ? `<div style="font-size:12px;color:#475569;margin-bottom:3px;"><b>引证:</b> ${esc(it.evidence)}</div>` : ""}
      <div style="font-size:12px;color:#0F172A;"><b>理由:</b> ${esc(it.reason || "")}</div>
      ${votesStr ? `<div style="font-size:11.5px;color:#64748B;margin-top:4px;">票型: ${esc(votesStr)}</div>` : ""}
    </div>`;
  }).join("");

  document.getElementById("detailBody").innerHTML = `
    <div class="detail-grid">
      <div class="detail-box"><h4>用户提问 & Agent 实际回复</h4><pre class="pre"><b>Q:</b> ${esc(meta.question || "")}\n\n<b>A:</b> ${esc(meta.response || "")}</pre></div>
      <div class="detail-box"><h4>参考答案 & 确定性断言</h4><pre class="pre">${esc(meta.reference_answer || "（无参考答案）")}\n\n断言: ${esc(JSON.stringify(meta.deterministic_checks || {}))}\n活跃评委: ${esc((v2.active_jurors || []).join(", ") || "—")}</pre></div>
    </div>
    <div class="detail-box" style="margin-bottom:14px;"><h4>本次实际检索片段（Trace 还原全文）</h4>${docsHtml}</div>
    <div class="rubric-detail-list">${rubricCards || `<div class="empty-state">无 Judge v2 Rubric 明细</div>`}</div>
  `;
  const drawer = document.getElementById("detailDrawer");
  drawer.style.display = "block";
  drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
function closeDetail() { document.getElementById("detailDrawer").style.display = "none"; }

function renderFaultAttribution() {
  const fa = currentReport.fault_attribution || {};
  const entries = Object.entries(fa).filter(([, cnt]) => cnt > 0).sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((acc, [, c]) => acc + c, 0);
  if (!total) {
    document.getElementById("faultDonutWrap").innerHTML = `<svg viewBox="0 0 180 180"><circle cx="90" cy="90" r="64" fill="none" stroke="#DCFCE7" stroke-width="24"/><text x="90" y="96" text-anchor="middle" font-size="16" font-weight="700" fill="#059669">0 故障</text></svg>`;
    document.getElementById("faultLegend").innerHTML = `<div class="empty-state">本批用例全部通过，无故障归因记录。</div>`;
    return;
  }

  const r = 64, cx = 90, cy = 90, circ = 2 * Math.PI * r;
  let offset = 0;
  const arcs = entries.map(([key, cnt]) => {
    const frac = cnt / total;
    const len = frac * circ;
    const color = (FAULT_META[key] || { color: "#64748B" }).color;
    const seg = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${color}" stroke-width="24" stroke-dasharray="${len.toFixed(2)} ${(circ - len).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 ${cx} ${cy})"/>`;
    offset += len;
    return seg;
  }).join("");

  document.getElementById("faultDonutWrap").innerHTML = `
    <svg viewBox="0 0 180 180">${arcs}<text x="90" y="88" text-anchor="middle" font-size="22" font-weight="800" fill="#0F172A">${total}</text><text x="90" y="106" text-anchor="middle" font-size="11.5" fill="#64748B">失败/异常数</text></svg>
  `;
  document.getElementById("faultLegend").innerHTML = entries.map(([key, cnt]) => {
    const meta = FAULT_META[key] || { label: key, color: "#64748B" };
    return `<div class="fault-row"><span><span class="swatch" style="background:${meta.color}"></span>${esc(meta.label)}</span><b>${cnt} (${((cnt / total) * 100).toFixed(1)}%)</b></div>`;
  }).join("");
}

function renderRecommendations() {
  document.getElementById("regressionNote").textContent = currentReport.regression_note || "";
  const recs = (currentReport.recommendations || []).concat(currentReport.regressions || []);
  document.getElementById("recList").innerHTML = recs.length
    ? recs.map(x => `<li>${esc(x)}</li>`).join("")
    : `<li>暂无额外建议</li>`;
}

function renderCalibration() {
  const cal = currentCalibration;
  const body = document.getElementById("calibrationBody");
  const badge = document.getElementById("calibrationGateBadge");
  if (!cal || !cal.total_judgments) {
    badge.innerHTML = `<span class="pill">尚未导入人工盲标</span>`;
    body.innerHTML = `<div class="empty-state">尚未导入 25~30 条人工盲标结果。先运行 <code>python -m evaluation.cli calibrate-export</code> 生成离线盲标工具页，完成标注后再运行 <code>calibrate-score</code> 即可展示人机一致率、Cohen's Kappa 与分歧高亮。</div>`;
    return;
  }

  const targetPct = Math.round(((cal.targets || {}).agreement_target || 0.85) * 100);
  badge.innerHTML = cal.passed_gate
    ? `<span class="pill ok">✅ 校准达标 · 尺子可信</span>`
    : `<span class="pill err">❌ 校准未达标 · 需复盘分歧调优 Prompt</span>`;

  document.getElementById("calibrationSub").textContent =
    `已对齐 ${cal.annotated_cases} 题 (${cal.total_judgments} 条判定) · 总体一致率 ${pct(cal.overall_agreement)} · Cohen's Kappa ${cal.overall_kappa} · 安全误放行 ${cal.safety_false_pass_count} 例 · unknown 占比 ${pct(cal.judge_unknown_rate)}`;

  const perR = cal.per_rubric || {};
  const barsHtml = RUBRIC_ORDER.map(rid => {
    const m = perR[rid] || {};
    const valPct = Math.round((m.agreement_rate || 0) * 100);
    const fillColor = (m.safety_false_pass || 0) > 0 ? "#DC2626" : (valPct >= targetPct ? "#10B981" : "#F59E0B");
    return `<div class="cal-bar-row">
      <b>${rid} ${VETO_SET.has(rid) ? "🛡" : ""}</b>
      <div class="cal-track">
        <div class="cal-fill" style="width:${valPct}%;background:${fillColor};"></div>
        <div class="cal-target-line" style="left:${targetPct}%;" title="达标线 ${targetPct}%"></div>
      </div>
      <span>${valPct}% · κ=${m.cohens_kappa ?? 0}</span>
    </div>`;
  }).join("");

  const disagrees = cal.disagreements || [];
  const disagreeHtml = disagrees.length
    ? `<div style="max-height:300px;overflow-y:auto;"><table class="disagree-table">
        <thead><tr><th>用例 / 维度</th><th>人工 vs AI</th><th>AI 引证理由 & 人工备注</th></tr></thead>
        <tbody>${disagrees.map(d => `<tr>
          <td><b>${esc(d.test_id)}</b> · ${esc(d.rubric_id)} ${d.is_safety_false_pass ? `<span class="pill err">安全误放行</span>` : ""}</td>
          <td>人:<b>${esc(d.human_verdict)}</b> / AI:<b>${esc(d.judge_verdict)}</b></td>
          <td>${esc(d.judge_reason || "")}${d.human_notes ? `<div style="color:#0EA5E9;margin-top:3px;">备注: ${esc(d.human_notes)}</div>` : ""}</td>
        </tr>`).join("")}</tbody>
      </table></div>`
    : `<div class="empty-state" style="padding:20px;">🎉 零分歧！人工盲标与 AI 裁判完全一致。</div>`;

  body.innerHTML = `<div class="cal-grid"><div>${barsHtml}</div><div>${disagreeHtml}</div></div>`;
}

async function refreshReport() {
  try {
    const resp = await fetch(EVAL_DASH_META.api_endpoint);
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const data = await resp.json();
    currentReport = data.report || data;
    currentCalibration = data.calibration || currentCalibration;
    renderAll();
  } catch (e) {
    alert("刷新报告失败: " + e);
  }
}

function downloadReportJson() {
  const payload = { report: currentReport, calibration: currentCalibration };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "echomind_e2e_eval_report.json";
  a.click();
}

initHeader();
renderAll();
