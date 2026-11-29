const KIND_META = {
  intent:        { label: "意图识别",   color: "#4F46E5" },
  routing:       { label: "路由决策",   color: "#7C3AED" },
  parallel:      { label: "并行协作",   color: "#9333EA" },
  agent_turn:    { label: "Agent 轮次", color: "#2563EB" },
  llm_call:      { label: "LLM 生成",   color: "#0284C7" },
  tool_call:     { label: "工具调用",   color: "#0D9488" },
  retrieval:     { label: "RAG 检索",   color: "#059669" },
  query_rewrite: { label: "Query 改写", color: "#D97706" },
  vector_recall: { label: "向量召回",   color: "#16A34A" },
  rerank:        { label: "LLM 重排",   color: "#EA580C" },
  composer:      { label: "结果合成",   color: "#E11D48" },
  internal:      { label: "内部节点",   color: "#64748B" },
};

let allTraces = Array.isArray(INITIAL_TRACES) ? INITIAL_TRACES : [];
let selectedTraceIdx = 0;
let selectedSpanId = null;
let collapsedSpanIds = new Set();
let currentSource = DASHBOARD_META.source || "online";

function esc(val) {
  if (val === null || val === undefined) return "";
  return String(val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtMs(ms) {
  const n = Number(ms || 0);
  if (n >= 1000) return (n / 1000).toFixed(2) + " s";
  return n.toFixed(1) + " ms";
}

function fmtNum(n) {
  return Number(n || 0).toLocaleString("zh-CN");
}

function kindInfo(kind) {
  return KIND_META[kind] || KIND_META.internal;
}

function traceStatusPill(status) {
  const s = (status || "ok").toLowerCase();
  if (s === "success" || s === "ok") return '<span class="pill pill-ok">SUCCESS</span>';
  if (s === "partial") return '<span class="pill pill-partial">PARTIAL</span>';
  if (s === "timeout") return '<span class="pill pill-err">TIMEOUT</span>';
  if (s === "cancelled") return '<span class="pill pill-err">CANCELLED</span>';
  return `<span class="pill pill-err">${esc(s.toUpperCase())}</span>`;
}

function traceSourceLabel(trace) {
  const src = (trace && trace.metadata && trace.metadata.source) || "";
  if (src === "eval") return '<span class="pill pill-multi">EVAL</span>';
  if (src === "cli") return '<span class="pill pill-cache">CLI</span>';
  if (src === "online") return '<span class="pill pill-ok">ONLINE</span>';
  return "";
}

function resolveDocContent(doc, trace) {
  if (typeof doc === "string") return doc;
  if (!doc || typeof doc !== "object") return String(doc || "");
  if (doc.content) return doc.content;
  const docsPool = (trace && trace.documents) || {};
  if (doc.doc_ref && docsPool[doc.doc_ref]) {
    return docsPool[doc.doc_ref];
  }
  return JSON.stringify(doc, null, 2);
}

function hydrateDocList(list, trace) {
  if (!Array.isArray(list)) return [];
  const docsPool = (trace && trace.documents) || {};
  return list.map(item => {
    if (item && typeof item === "object" && !item.content && item.doc_ref && docsPool[item.doc_ref]) {
      return { ...item, content: docsPool[item.doc_ref] };
    }
    return item;
  });
}

function hydrateToolOutput(output, trace) {
  if (!output || typeof output !== "object") return output;
  if (Array.isArray(output.results)) {
    return { ...output, results: hydrateDocList(output.results, trace) };
  }
  return output;
}

function buildTreeFromFlat(spans) {
  const map = new Map();
  const order = [];
  (spans || []).forEach(sp => {
    const node = { ...sp, children: [] };
    map.set(sp.span_id, node);
    order.push(sp.span_id);
  });
  const roots = [];
  order.forEach(sid => {
    const node = map.get(sid);
    const pid = node.parent_id;
    if (pid && map.has(pid) && pid !== sid) {
      map.get(pid).children.push(node);
    } else {
      roots.push(node);
    }
  });
  return roots;
}

function flattenVisibleTree(roots, depth = 0, out = []) {
  (roots || []).forEach(node => {
    out.push({ node, depth });
    if (node.children && node.children.length > 0 && !collapsedSpanIds.has(node.span_id)) {
      flattenVisibleTree(node.children, depth + 1, out);
    }
  });
  return out;
}

function mergeIntervalsMs(intervals) {
  if (!intervals || intervals.length === 0) return 0;
  const sorted = intervals
    .map(([s, e]) => [Number(s || 0), Math.max(Number(s || 0), Number(e || 0))])
    .sort((a, b) => a[0] - b[0]);
  let total = 0;
  let [curS, curE] = sorted[0];
  for (let i = 1; i < sorted.length; i++) {
    const [ns, ne] = sorted[i];
    if (ns <= curE) {
      if (ne > curE) curE = ne;
    } else {
      total += (curE - curS);
      curS = ns;
      curE = ne;
    }
  }
  total += (curE - curS);
  return total;
}

function getRetrievalStats(trace) {
  const spans = trace.spans || [];
  const retSpans = spans.filter(s => s.kind === "retrieval");
  let subQueries = 0;
  let candidates = 0;
  let finalDocs = 0;
  let rerankedCount = 0;
  retSpans.forEach(s => {
    const a = s.attributes || {};
    subQueries += Array.isArray(a.sub_queries) ? a.sub_queries.length : 0;
    candidates += Number(a.candidate_count || (Array.isArray(a.candidates_before_rerank) ? a.candidates_before_rerank.length : 0));
    finalDocs += Number(a.result_count || (Array.isArray(a.final_results) ? a.final_results.length : 0));
    if (a.reranked) rerankedCount += 1;
  });
  return { count: retSpans.length, subQueries, candidates, finalDocs, rerankedCount };
}

function renderKpis(trace) {
  const grid = document.getElementById("kpiGrid");
  if (!trace) {
    grid.innerHTML = "";
    return;
  }
  const spans = trace.spans || [];
  const totalMs = Number(trace.total_latency_ms || 0);
  const llmCalls = Number(trace.llm_call_count || 0);
  const inTok = Number(trace.total_input_tokens || 0);
  const outTok = Number(trace.total_output_tokens || 0);
  const totalTok = Number(trace.total_tokens || (inTok + outTok));
  const toolTotal = Number(trace.tool_call_count || 0);
  const toolOk = Number(trace.tool_success_count || 0);
  const toolRate = toolTotal > 0 ? ((toolOk / toolTotal) * 100).toFixed(1) + "%" : "无工具调用";
  const models = Array.from(new Set(spans.map(s => s.model || (s.attributes && s.attributes.model)).filter(Boolean)));
  const ret = getRetrievalStats(trace);

  grid.innerHTML = `
    <div class="kpi-card blue">
      <div class="kpi-label"><span>端到端总耗时</span>${traceStatusPill(trace.status)}</div>
      <div class="kpi-value">${fmtMs(totalMs)}</div>
      <div class="kpi-sub">共 ${spans.length} 个嵌套 Span · ${trace.agent_types && trace.agent_types.length > 1 ? "多 Agent 并行" : "单 Agent 执行"}</div>
    </div>
    <div class="kpi-card purple">
      <div class="kpi-label"><span>LLM 调用次数</span><span class="kpi-badge">${models.length || 0} 模型</span></div>
      <div class="kpi-value">${llmCalls} 次</div>
      <div class="kpi-sub">${esc(models.join(", ") || "未调用模型 / 缓存命中")}</div>
    </div>
    <div class="kpi-card orange">
      <div class="kpi-label"><span>总 Token 消耗</span><span class="kpi-badge">Input / Output</span></div>
      <div class="kpi-value">${fmtNum(totalTok)}</div>
      <div class="kpi-sub"><span class="pill pill-agent">↑ ${fmtNum(inTok)} in</span><span class="pill pill-token">↓ ${fmtNum(outTok)} out</span></div>
    </div>
    <div class="kpi-card emerald">
      <div class="kpi-label"><span>工具执行成功率</span><span class="kpi-badge">${toolOk} / ${toolTotal}</span></div>
      <div class="kpi-value">${toolRate}</div>
      <div class="kpi-sub">调用工具：${esc((trace.tools_used || []).join("、") || "无")}</div>
    </div>
    <div class="kpi-card teal">
      <div class="kpi-label"><span>RAG 检索命中摘要</span><span class="kpi-badge">${ret.count} 次检索</span></div>
      <div class="kpi-value">${ret.count > 0 ? ret.candidates + " → " + ret.finalDocs : "未触发"}</div>
      <div class="kpi-sub">${ret.count > 0 ? "改写 " + ret.subQueries + " 条子查询 · 重排 " + ret.rerankedCount + " 次" : "本轮无需检索知识库"}</div>
    </div>
  `;
}

function renderSidebar() {
  const listEl = document.getElementById("traceList");
  const countEl = document.getElementById("traceCountBadge");
  const q = (document.getElementById("searchInput").value || "").trim().toLowerCase();
  const filtered = allTraces
    .map((t, idx) => ({ t, idx }))
    .filter(({ t }) => {
      if (!q) return true;
      const hay = [
        t.query, t.request_id, t.intent, t.primary_agent,
        t.status, (t.metadata && t.metadata.source),
        ...(t.supporting_agents || []), ...(t.tools_used || [])
      ].filter(Boolean).join(" ").toLowerCase();
      return hay.includes(q);
    });

  countEl.textContent = filtered.length + " 条";
  if (filtered.length === 0) {
    listEl.innerHTML = '<div class="empty-state" style="padding:28px 12px;">暂无匹配的 Trace 记录</div>';
    return;
  }

  listEl.innerHTML = filtered.map(({ t, idx }) => {
    const active = idx === selectedTraceIdx ? "active" : "";
    const multi = (t.supporting_agents || []).length > 0;
    const statusCls = t.status === "success" ? "pill-ok" : t.status === "partial" ? "pill-partial" : "pill-err";
    return `
      <div class="trace-item ${active}" onclick="selectTrace(${idx})">
        <div class="trace-item-q">${esc(t.query || "(空提问)")}</div>
        <div class="trace-item-meta">
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            ${traceSourceLabel(t)}
            <span class="pill pill-intent">${esc(t.intent || "unknown")}</span>
            <span class="pill ${multi ? "pill-multi" : "pill-agent"}">${esc(t.primary_agent || "general")}${multi ? "+" + t.supporting_agents.length : ""}</span>
            <span class="pill ${statusCls}">${esc(t.status || "ok")}</span>
          </div>
          <span style="font-variant-numeric:tabular-nums;">${fmtMs(t.total_latency_ms)} · ${fmtNum(t.total_tokens)} tok</span>
        </div>
      </div>
    `;
  }).join("");
}

function renderStageCharts(trace) {
  const spans = trace.spans || [];
  // 通用识别容器节点：只要某 span 被作为 parent_id，就不计入叶子原子耗时，无需硬编码工具名
  const parentIds = new Set(spans.map(s => s.parent_id).filter(Boolean));
  const phaseOrder = ["intent", "routing", "query_rewrite", "vector_recall", "rerank", "llm_call", "tool_call", "composer", "internal"];
  const phaseIntervals = {};
  const phaseCum = {};

  spans.forEach(s => {
    if (parentIds.has(s.span_id)) return;
    if (s.kind === "parallel" || s.kind === "agent_turn" || s.kind === "retrieval") return;
    const k = phaseOrder.includes(s.kind) ? s.kind : "internal";
    if (!phaseIntervals[k]) phaseIntervals[k] = [];
    const start = Number(s.start_time_ms || 0);
    const end = Math.max(start, Number(s.end_time_ms || (start + Number(s.duration_ms || 0))));
    phaseIntervals[k].push([start, end]);
    phaseCum[k] = (phaseCum[k] || 0) + Number(s.duration_ms || 0);
  });

  // 按各阶段去重后的墙钟时间区间并集统计，避免并发子任务把耗时占比放大数倍
  const phaseWall = {};
  Object.keys(phaseIntervals).forEach(k => {
    phaseWall[k] = mergeIntervalsMs(phaseIntervals[k]);
  });

  const activePhases = phaseOrder.filter(k => (phaseWall[k] || 0) > 0);
  const sumWall = activePhases.reduce((a, k) => a + phaseWall[k], 0) || 1;

  const stackedSegs = activePhases.map(k => {
    const pct = (phaseWall[k] / sumWall) * 100;
    const info = kindInfo(k);
    const cumNote = phaseCum[k] > phaseWall[k] * 1.15 ? `（并发累计 ${fmtMs(phaseCum[k])}）` : "";
    return `<div class="stacked-seg" style="width:${pct.toFixed(2)}%;background:${info.color};" title="${info.label}: 墙钟 ${fmtMs(phaseWall[k])}${cumNote} (${pct.toFixed(1)}%)"></div>`;
  }).join("");

  const legends = activePhases.map(k => {
    const pct = (phaseWall[k] / sumWall) * 100;
    const info = kindInfo(k);
    const hasOverlap = phaseCum[k] > phaseWall[k] * 1.15;
    const overlapHint = hasOverlap ? ` <span style="color:var(--text-muted);font-size:11px;">[累计 ${fmtMs(phaseCum[k])}]</span>` : "";
    return `<span class="legend-item"><span class="legend-dot" style="background:${info.color};"></span>${info.label} <b>${fmtMs(phaseWall[k])}</b> (${pct.toFixed(1)}%)${overlapHint}</span>`;
  }).join("");

  // Token 消耗节点排行
  const tokSpans = spans.filter(s => (Number(s.input_tokens || 0) + Number(s.output_tokens || 0)) > 0);
  const totalTok = Number(trace.total_tokens || 0) || tokSpans.reduce((a, s) => a + (s.input_tokens || 0) + (s.output_tokens || 0), 0) || 1;
  const tokRows = tokSpans.length === 0
    ? '<div style="font-size:12.5px;color:var(--text-muted);padding:12px 0;">本次 Trace 无 Token 计数记录（或全部命中缓存）。</div>'
    : tokSpans.map(s => {
        const t = (s.input_tokens || 0) + (s.output_tokens || 0);
        const pctTotal = (t / totalTok) * 100;
        const inPct = (Number(s.input_tokens || 0) / totalTok) * 100;
        const outPct = (Number(s.output_tokens || 0) / totalTok) * 100;
        return `
          <div class="tok-row" style="cursor:pointer;" onclick="selectSpan('${esc(s.span_id)}')">
            <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:600;" title="${esc(s.name)}">${esc(s.name)}</span>
            <div class="tok-track" title="Input ${s.input_tokens} / Output ${s.output_tokens} (${pctTotal.toFixed(1)}%)">
              <div class="tok-in" style="width:${inPct.toFixed(2)}%"></div>
              <div class="tok-out" style="width:${outPct.toFixed(2)}%"></div>
            </div>
            <span style="text-align:right;font-variant-numeric:tabular-nums;color:var(--text-secondary);"><b>${fmtNum(t)}</b> (${pctTotal.toFixed(0)}%)</span>
          </div>
        `;
      }).join("");

  return `
    <div class="charts-row">
      <div class="panel chart-card">
        <div class="panel-title">⏱ 阶段耗时分布（按原子阶段墙钟去重统计）</div>
        <div class="stacked-bar">${stackedSegs || '<div style="width:100%;background:#E2E8F0;"></div>'}</div>
        <div class="legend-grid">${legends || '<span style="color:var(--text-muted)">暂无阶段耗时数据</span>'}</div>
      </div>
      <div class="panel chart-card">
        <div class="panel-title" style="justify-content:space-between;">
          <span>🔥 Token 消耗分布</span>
          <span style="font-size:11px;font-weight:600;color:var(--text-muted);">
            <span style="color:#3B82F6;">■</span> Input &nbsp;<span style="color:#F59E0B;">■</span> Output
          </span>
        </div>
        <div class="token-bars">${tokRows}</div>
      </div>
    </div>
  `;
}

function isSpanWarningOrError(span) {
  if (span.status === "error") return true;
  const attrs = span.attributes || {};
  if (span.kind === "tool_call" && (attrs.success === false || attrs.result_success === false)) {
    return true;
  }
  return false;
}

function renderWaterfallHtml(trace) {
  const roots = buildTreeFromFlat(trace.spans || []);
  const rows = flattenVisibleTree(roots);
  const totalMs = Math.max(Number(trace.total_latency_ms || 0), 1);

  const ticks = [0, 0.25, 0.5, 0.75, 1.0].map(r => `<span>${fmtMs(totalMs * r)}</span>`).join("");

  const rowHtml = rows.map(({ node, depth }) => {
    const info = kindInfo(node.kind);
    const hasKids = node.children && node.children.length > 0;
    const isCollapsed = collapsedSpanIds.has(node.span_id);
    const isSel = node.span_id === selectedSpanId;
    const leftPct = Math.max(0, Math.min(99, (Number(node.start_time_ms || 0) / totalMs) * 100));
    const rawWidthPct = (Number(node.duration_ms || 0) / totalMs) * 100;
    const widthPct = Math.max(0.8, Math.min(100 - leftPct, rawWidthPct));
    const tokTotal = Number(node.input_tokens || 0) + Number(node.output_tokens || 0);
    const isErr = isSpanWarningOrError(node);
    const barColor = node.status === "error" ? "#DC2626" : (isErr ? "#D97706" : info.color);
    const labelOnRight = leftPct + widthPct < 78;
    const labelStyle = labelOnRight
      ? `left:calc(${(leftPct + widthPct).toFixed(2)}% + 6px);`
      : `right:calc(${(100 - leftPct).toFixed(2)}% + 6px);`;

    return `
      <div class="wf-row ${isSel ? "selected" : ""}" onclick="selectSpan('${esc(node.span_id)}')">
        <div class="wf-name-cell" style="padding-left:${depth * 20}px;">
          <button class="wf-toggle ${hasKids ? "" : "leaf"}" onclick="event.stopPropagation(); toggleCollapse('${esc(node.span_id)}')">
            ${isCollapsed ? "▸" : "▾"}
          </button>
          <span class="kind-tag" style="background:${barColor};">${info.label}</span>
          <span class="wf-span-title" title="${esc(node.name)}">${esc(node.name)}</span>
          ${isErr ? '<span class="wf-err-dot" title="执行失败或业务未成功"></span>' : ""}
        </div>
        <div class="wf-track">
          <div class="wf-bar" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%;background:${barColor};"></div>
          <span class="wf-bar-label" style="${labelStyle}">${fmtMs(node.duration_ms)}</span>
        </div>
        <div class="wf-metrics">
          <span class="wf-dur">${fmtMs(node.duration_ms)}</span>
          ${tokTotal > 0 ? `<span class="wf-tok">↑${node.input_tokens} ↓${node.output_tokens}</span>` : ""}
        </div>
      </div>
    `;
  }).join("");

  return `
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">🌊 嵌套 Span 瀑布流时间轴（点击任意节点下钻查看原始数据）</span>
        <div class="wf-toolbar">
          <button class="btn btn-light" onclick="expandAllSpans()">全部展开</button>
          <button class="btn btn-light" onclick="collapseAllSpans()">折叠子节点</button>
        </div>
      </div>
      <div class="wf-header">
        <div>节点层级 / 阶段类型</div>
        <div class="wf-ticks">${ticks}</div>
        <div style="text-align:right;">耗时 / Token</div>
      </div>
      <div class="wf-body">${rowHtml || '<div class="empty-state">该请求无 Span 记录</div>'}</div>
    </div>
  `;
}

function docKey(d, trace) {
  if (typeof d === "string") return d;
  if (!d || typeof d !== "object") return String(d);
  if (d.doc_ref) return (d.document_id || "") + "::" + d.doc_ref;
  const content = resolveDocContent(d, trace);
  return (d.document_id || "") + "::" + (d.title || "") + "::" + content.slice(0, 80);
}

function renderDocCard(doc, rank, beforeIndexMap, isAfter, trace) {
  const isObj = doc && typeof doc === "object";
  const title = isObj ? (doc.title || doc.document_id || ("文档 #" + (rank + 1))) : ("条目 #" + (rank + 1));
  const topic = isObj && doc.topic ? `<span class="pill pill-intent">${esc(doc.topic)}</span>` : "";
  const score = isObj && doc.score !== undefined ? `<span class="pill pill-cache">score: ${Number(doc.score).toFixed(3)}</span>` : "";
  const docId = isObj && doc.document_id ? `<span style="font-size:11px;color:var(--text-muted);font-family:monospace;">${esc(doc.document_id)}</span>` : "";
  const content = resolveDocContent(doc, trace);

  let deltaBadge = "";
  let promoted = false;
  if (isAfter && beforeIndexMap) {
    const prevIdx = beforeIndexMap.get(docKey(doc, trace));
    if (prevIdx !== undefined) {
      if (prevIdx > rank) {
        deltaBadge = `<span class="doc-delta-up">#${prevIdx + 1} → #${rank + 1} ▲</span>`;
        promoted = true;
      } else if (prevIdx < rank) {
        deltaBadge = `<span class="doc-delta-down">#${prevIdx + 1} → #${rank + 1} ▼</span>`;
      } else {
        deltaBadge = `<span class="doc-delta-same">保持 #${rank + 1}</span>`;
      }
    }
  }

  return `
    <div class="doc-card ${promoted ? "promoted" : ""}">
      <div class="doc-card-head">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span class="doc-rank">#${rank + 1}</span>
          <span class="doc-title">${esc(title)}</span>
          ${topic}
          ${score}
        </div>
        <div style="display:flex;align-items:center;gap:6px;">
          ${deltaBadge}
          ${docId}
        </div>
      </div>
      <div class="doc-body">${esc(content)}</div>
    </div>
  `;
}

function renderSpanInspector(trace, span) {
  if (!span) {
    return `
      <div class="panel">
        <div class="panel-head"><span class="panel-title">🔍 Span 下钻详情</span></div>
        <div class="empty-state">请点击上方瀑布流中的任意节点查看详情</div>
      </div>
    `;
  }

  const info = kindInfo(span.kind);
  const attrs = span.attributes || {};
  const totalTraceTok = Number(trace.total_tokens || 0);
  const spanTok = Number(span.input_tokens || 0) + Number(span.output_tokens || 0);
  const tokShare = totalTraceTok > 0 ? ((spanTok / totalTraceTok) * 100).toFixed(1) + "%" : "0%";
  const totalTraceMs = Number(trace.total_latency_ms || 0);
  const durShare = totalTraceMs > 0 ? ((Number(span.duration_ms || 0) / totalTraceMs) * 100).toFixed(1) + "%" : "0%";
  const spanModel = span.model || attrs.model || "-";

  let richSections = "";

  // 1) Intent 三路得分与实体
  if (span.kind === "intent") {
    const scores = attrs.source_scores || {};
    const scoreRows = Object.entries(scores).map(([k, v]) => {
      const pct = Math.max(0, Math.min(100, Number(v || 0) * 100));
      return `
        <div class="score-row">
          <span style="font-weight:650;">${esc(k)}</span>
          <div class="score-bar-bg"><div class="score-bar-fill" style="width:${pct.toFixed(1)}%;"></div></div>
          <span style="text-align:right;font-variant-numeric:tabular-nums;font-weight:700;">${Number(v || 0).toFixed(3)}</span>
        </div>
      `;
    }).join("");
    const cacheBadge = attrs.cache_hit ? '<span class="pill pill-cache">CACHE HIT (0 Token)</span> ' : "";
    richSections += `
      <div class="section-block">
        <div class="section-head"><span>🎯 意图识别三路融合得分与判定</span><span>${cacheBadge}<span class="pill pill-intent">${esc(attrs.intent || "-")} · conf ${attrs.confidence ?? "-"}</span></span></div>
        <div class="section-content">
          ${scoreRows || '<div style="color:var(--text-muted);font-size:12.5px;">无三路得分明细</div>'}
          ${attrs.reasoning ? `<div style="margin-top:10px;font-size:12.5px;"><b>判定依据：</b>${esc(attrs.reasoning)}</div>` : ""}
          <div style="margin-top:10px;font-size:12.5px;"><b>提取实体：</b><code>${esc(JSON.stringify(attrs.entities || {}))}</code></div>
        </div>
      </div>
    `;
  }

  // 2) Routing 领域得分 / 降级路由
  if (span.kind === "routing") {
    const dscores = attrs.domain_scores || {};
    const dRows = Object.entries(dscores).map(([k, v]) => {
      const pct = Math.max(0, Math.min(100, Number(v || 0) * 100));
      return `
        <div class="score-row">
          <span style="font-weight:650;">${esc(k)}</span>
          <div class="score-bar-bg"><div class="score-bar-fill" style="width:${pct.toFixed(1)}%;background:linear-gradient(90deg,#7C3AED,#A855F7);"></div></div>
          <span style="text-align:right;font-variant-numeric:tabular-nums;font-weight:700;">${Number(v || 0).toFixed(3)}</span>
        </div>
      `;
    }).join("");
    const headerRight = attrs.from_agent
      ? `<span class="pill pill-partial">故障回退：${esc(attrs.from_agent)} → ${esc(attrs.to_agent || "general")}</span>`
      : `<span class="pill pill-multi">主: ${esc(attrs.primary_agent || "-")} ${attrs.supporting_agents && attrs.supporting_agents.length ? "/ 辅: " + esc(attrs.supporting_agents.join(", ")) : ""}</span>`;
    richSections += `
      <div class="section-block">
        <div class="section-head"><span>🧭 路由决策与领域评分</span>${headerRight}</div>
        <div class="section-content">
          ${dRows}
          <div style="margin-top:8px;font-size:12.5px;color:var(--text-secondary);"><b>路由理由：</b>${esc(attrs.reason || "-")}</div>
        </div>
      </div>
    `;
  }

  // 3) Query Rewrite 改写子查询
  if (span.kind === "query_rewrite" || (span.kind === "retrieval" && Array.isArray(attrs.sub_queries))) {
    const subqs = attrs.sub_queries || [];
    const subqItems = subqs.map((sq, i) => `
      <div class="subq-item">
        <span class="subq-idx">${i + 1}</span>
        <span>${esc(sq)}</span>
        ${i === 0 ? '<span class="pill pill-intent" style="margin-left:auto;">原始查询</span>' : '<span class="pill pill-token" style="margin-left:auto;">改写扩展</span>'}
      </div>
    `).join("");
    richSections += `
      <div class="section-block">
        <div class="section-head"><span>✨ Query 改写子查询（共 ${subqs.length} 条）</span><span>原始 Query: ${esc(attrs.query || "")}</span></div>
        <div class="section-content"><div class="subq-list">${subqItems || "无改写子查询"}</div></div>
      </div>
    `;
  }

  // 4) Vector Recall 召回文档
  if (span.kind === "vector_recall") {
    const docs = Array.isArray(attrs.results) ? attrs.results : [];
    richSections += `
      <div class="section-block">
        <div class="section-head">
          <span>🧲 向量召回原始文档（命中 ${docs.length} 条）</span>
          <span>${attrs.cached ? '<span class="pill pill-cache">CACHE HIT</span>' : '<span class="pill pill-agent">LIVE QUERY</span>'}</span>
        </div>
        <div class="section-content">
          <div style="margin-bottom:10px;font-size:12.5px;"><b>子查询：</b>${esc(attrs.sub_query || "")} &nbsp;|&nbsp; <b>Topic：</b>${esc(attrs.topic || "all")}</div>
          ${docs.length ? docs.map((d, i) => renderDocCard(d, i, null, false, trace)).join("") : '<div style="color:var(--text-muted);font-size:12.5px;">本次子查询未召回文档</div>'}
        </div>
      </div>
    `;
  }

  // 5) Retrieval / Rerank 重排前后文档完整正文对比
  if (span.kind === "retrieval" || span.kind === "rerank") {
    const beforeDocs = Array.isArray(attrs.candidates_before_rerank)
      ? attrs.candidates_before_rerank
      : (Array.isArray(attrs.before_docs) ? attrs.before_docs : []);
    const afterDocs = Array.isArray(attrs.final_results)
      ? attrs.final_results
      : (Array.isArray(attrs.after_docs) ? attrs.after_docs : []);
    const beforeMap = new Map();
    beforeDocs.forEach((d, idx) => beforeMap.set(docKey(d, trace), idx));

    richSections += `
      <div class="section-block">
        <div class="section-head">
          <span>⚖️ 重排前后文档完整正文对比（文档池自动还原全文，未截断）</span>
          <span>
            ${attrs.rerank_preview_char_limit ? `<span class="pill pill-partial">重排打分基线截断: [:${attrs.rerank_preview_char_limit}]</span> ` : ""}
            ${attrs.reranked ? '<span class="pill pill-ok">已 LLM 重排</span>' : '<span class="pill pill-partial">未触发重排 / 保持原序</span>'}
          </span>
        </div>
        <div class="section-content">
          <div class="compare-grid">
            <div>
              <div class="doc-col-title before"><span>重排前候选池（Before Rerank）</span><span>${beforeDocs.length} 篇</span></div>
              ${beforeDocs.length ? beforeDocs.map((d, i) => renderDocCard(d, i, null, false, trace)).join("") : '<div style="color:var(--text-muted);font-size:12.5px;">无候选文档</div>'}
            </div>
            <div>
              <div class="doc-col-title after"><span>重排后最终 Top-K（After Rerank）</span><span>${afterDocs.length} 篇</span></div>
              ${afterDocs.length ? afterDocs.map((d, i) => renderDocCard(d, i, beforeMap, true, trace)).join("") : '<div style="color:var(--text-muted);font-size:12.5px;">无最终返回文档</div>'}
            </div>
          </div>
        </div>
      </div>
    `;
  }

  // 6) Tool Call 原始入参 / 出参（红绿状态与 KPI 工具成功率口径完全一致）
  if (span.kind === "tool_call") {
    const toolOk = span.status === "ok" && attrs.success !== false && attrs.result_success !== false;
    const badgeCls = toolOk ? "pill-ok" : (attrs.success === false || span.status === "error" ? "pill-err" : "pill-partial");
    const badgeText = toolOk ? (attrs.tool_name || span.name) : `${attrs.tool_name || span.name} · 未成功`;
    const hydratedOutput = hydrateToolOutput(attrs.output ?? {}, trace);
    richSections += `
      <div class="section-block">
        <div class="section-head">
          <span>🛠 工具原始入参 / 出参（业务数据完整保留）</span>
          <span class="pill ${badgeCls}">${esc(badgeText)}</span>
        </div>
        <div class="section-content">
          ${attrs.error ? `<div style="margin-bottom:10px;font-size:12.5px;color:#B45309;"><b>返回说明：</b>${esc(attrs.error)}</div>` : ""}
          <div class="compare-grid">
            <div>
              <div class="doc-col-title before"><span>原始入参 (Input)</span></div>
              <pre class="code-block">${esc(JSON.stringify(attrs.input ?? {}, null, 2))}</pre>
            </div>
            <div>
              <div class="doc-col-title after"><span>原始出参 (Output)</span></div>
              <pre class="code-block">${esc(JSON.stringify(hydratedOutput, null, 2))}</pre>
            </div>
          </div>
        </div>
      </div>
    `;
  }

  // 7) LLM Call / Composer / Agent Turn 输出文本与 Token 占比
  if (span.kind === "llm_call" || span.kind === "composer" || span.kind === "agent_turn") {
    const outText = attrs.output_text || attrs.response || "";
    const fallbackBadge = attrs.fallback ? '<span class="pill pill-partial">已降级为确定性拼接</span> ' : "";
    richSections += `
      <div class="section-block">
        <div class="section-head">
          <span>💬 模型 / Agent 原始输出与 Token 占比</span>
          <span>${fallbackBadge}<span class="pill pill-token">占本次请求总 Token ${tokShare}</span></span>
        </div>
        <div class="section-content">
          ${attrs.tool_use_names && attrs.tool_use_names.length ? `<div style="margin-bottom:10px;font-size:12.5px;"><b>触发工具调用：</b>${attrs.tool_use_names.map(t => `<span class="pill pill-agent">${esc(t)}</span>`).join(" ")}</div>` : ""}
          ${outText ? `<div class="doc-body" style="margin-top:0;">${esc(outText)}</div>` : '<div style="color:var(--text-muted);font-size:12.5px;">（本轮仅触发工具调用，无正文文本输出）</div>'}
        </div>
      </div>
    `;
  }

  const headerColor = span.status === "error" ? "#DC2626" : (isSpanWarningOrError(span) ? "#D97706" : info.color);

  return `
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">
          <span class="kind-tag" style="background:${headerColor};">${info.label}</span>
          <span>${esc(span.name)}</span>
        </span>
        <span style="font-size:11.5px;color:var(--text-muted);font-family:monospace;">span_id=${esc(span.span_id)} · parent=${esc(span.parent_id || "ROOT")}</span>
      </div>
      <div class="inspector-body">
        <div class="inspector-grid">
          <div class="mini-stat">
            <div class="mini-stat-k">节点耗时 / 占总耗时</div>
            <div class="mini-stat-v">${fmtMs(span.duration_ms)} <span style="font-size:12px;color:var(--text-muted);font-weight:600;">(${durShare})</span></div>
          </div>
          <div class="mini-stat">
            <div class="mini-stat-k">时间区间（相对偏移）</div>
            <div class="mini-stat-v">${fmtMs(span.start_time_ms)} → ${fmtMs(span.end_time_ms)}</div>
          </div>
          <div class="mini-stat">
            <div class="mini-stat-k">Token 用量 / 占总 Token</div>
            <div class="mini-stat-v">${fmtNum(spanTok)} <span style="font-size:12px;color:#C2410C;font-weight:600;">(↑${span.input_tokens || 0} ↓${span.output_tokens || 0} · ${tokShare})</span></div>
          </div>
          <div class="mini-stat">
            <div class="mini-stat-k">模型 / 状态</div>
            <div class="mini-stat-v">${esc(spanModel)} · <span style="color:${span.status === "error" ? "#DC2626" : "#059669"};">${esc(span.status || "ok").toUpperCase()}</span></div>
          </div>
        </div>
        ${span.error ? `<div style="padding:10px 13px;border-radius:10px;background:#FEF2F2;border:1px solid #FECACA;color:#B91C1C;font-size:12.5px;margin-bottom:12px;"><b>错误信息：</b>${esc(span.error)}</div>` : ""}
        ${richSections}
        <details class="section-block" style="margin-top:14px;">
          <summary class="section-head" style="cursor:pointer;"><span>📦 完整原始 Span Attributes JSON</span><span style="font-size:11px;color:var(--text-muted);">点击展开/收起</span></summary>
          <div class="section-content">
            <pre class="code-block">${esc(JSON.stringify(span, null, 2))}</pre>
          </div>
        </details>
      </div>
    </div>
  `;
}

function renderMain() {
  const mainEl = document.getElementById("mainStage");
  if (!allTraces.length) {
    renderKpis(null);
    mainEl.innerHTML = `
      <div class="panel">
        <div class="empty-state">
          <h3>暂无可展示的 Trace 数据</h3>
          <p>请先通过 <code>POST /chat</code> 发起对话或执行 <code>POST /eval/run</code>，也可以切换上方数据来源查看。</p>
        </div>
      </div>
    `;
    return;
  }

  if (selectedTraceIdx < 0 || selectedTraceIdx >= allTraces.length) {
    selectedTraceIdx = 0;
  }
  const trace = allTraces[selectedTraceIdx];
  const spans = trace.spans || [];
  if (!selectedSpanId || !spans.some(s => s.span_id === selectedSpanId)) {
    const preferred = spans.find(s => s.kind === "retrieval") || spans.find(s => s.kind === "rerank") || spans[0];
    selectedSpanId = preferred ? preferred.span_id : null;
  }
  const activeSpan = spans.find(s => s.span_id === selectedSpanId) || null;

  renderKpis(trace);

  const agentsPills = (trace.agent_types || []).map(a => `<span class="pill pill-agent">${esc(a)}</span>`).join(" ");
  const multiBadge = (trace.supporting_agents || []).length > 0 ? '<span class="pill pill-multi">双专业并行协作</span>' : "";

  mainEl.innerHTML = `
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">🧾 请求全景快照 · <code style="font-size:12px;color:#4338CA;">${esc(trace.request_id || "-")}</code></span>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          ${traceSourceLabel(trace)}
          <span class="pill pill-intent">意图: ${esc(trace.intent || "unknown")}</span>
          ${multiBadge}
          ${agentsPills}
          <span style="font-size:11.5px;color:var(--text-muted);">${esc(trace.started_at || "")}</span>
        </div>
      </div>
      <div class="summary-body">
        <div class="qa-box">
          <div class="qa-label">用户原始提问</div>
          <div class="qa-text">${esc(trace.query || "")}</div>
          <div class="meta-kv">
            <span class="pill pill-cache">user_id: ${esc(trace.user_id || "anonymous")}</span>
            <span class="pill pill-cache">conv_id: ${esc(trace.conv_id || "-")}</span>
            ${trace.error_code ? `<span class="pill pill-err">error: ${esc(trace.error_code)}</span>` : ""}
            ${trace.routing_reason ? `<span style="font-size:11.5px;color:var(--text-muted);">路由：${esc(trace.routing_reason)}</span>` : ""}
          </div>
        </div>
        <div class="qa-box">
          <div class="qa-label">模型最终回复</div>
          <div class="qa-text">${esc(trace.response || (trace.status === "timeout" ? "（请求超时未生成回复，请查看下方瀑布流定位卡点）" : ""))}</div>
        </div>
      </div>
    </div>
    ${renderStageCharts(trace)}
    ${renderWaterfallHtml(trace)}
    ${renderSpanInspector(trace, activeSpan)}
  `;
}

function selectTrace(idx) {
  selectedTraceIdx = idx;
  selectedSpanId = null;
  collapsedSpanIds = new Set();
  renderSidebar();
  renderMain();
}

function selectSpan(spanId) {
  selectedSpanId = spanId;
  renderMain();
}

function toggleCollapse(spanId) {
  if (collapsedSpanIds.has(spanId)) collapsedSpanIds.delete(spanId);
  else collapsedSpanIds.add(spanId);
  renderMain();
}

function expandAllSpans() {
  collapsedSpanIds.clear();
  renderMain();
}

function collapseAllSpans() {
  const trace = allTraces[selectedTraceIdx];
  if (!trace) return;
  const roots = buildTreeFromFlat(trace.spans || []);
  collapsedSpanIds = new Set();
  roots.forEach(r => {
    if (r.children && r.children.length) collapsedSpanIds.add(r.span_id);
  });
  renderMain();
}

function changeSource() {
  const sel = document.getElementById("sourceSelect");
  currentSource = sel.value || "online";
  refreshFromApi();
}

async function refreshFromApi(retryWithToken = true) {
  const btn = document.getElementById("btnRefresh");
  btn.textContent = "↻ 刷新中...";
  try {
    const headers = {};
    const savedToken = window.sessionStorage ? window.sessionStorage.getItem("echomind_admin_token") : "";
    if (savedToken) {
      headers["Authorization"] = "Bearer " + savedToken;
    }
    const url = `${DASHBOARD_META.api_endpoint}?source=${encodeURIComponent(currentSource)}&limit=30`;
    const resp = await fetch(url, { headers });
    if ((resp.status === 401 || resp.status === 403) && retryWithToken) {
      const token = window.prompt("当前服务已启用管理员鉴权，请输入 Admin Bearer Token（仅存当前标签页 sessionStorage）：");
      if (token && token.trim()) {
        if (window.sessionStorage) window.sessionStorage.setItem("echomind_admin_token", token.trim());
        return await refreshFromApi(false);
      }
      throw new Error("需要管理员 Bearer Token (HTTP " + resp.status + ")");
    }
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const data = await resp.json();
    if (Array.isArray(data.items)) {
      allTraces = data.items;
      selectedTraceIdx = 0;
      selectedSpanId = null;
      collapsedSpanIds = new Set();
      renderSidebar();
      renderMain();
    }
  } catch (e) {
    alert("刷新失败：" + e.message);
  } finally {
    btn.textContent = "↻ 刷新实时 Trace";
  }
}

function downloadCurrentJson() {
  const trace = allTraces[selectedTraceIdx];
  if (!trace) return;
  const blob = new Blob([JSON.stringify(trace, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "trace_" + (trace.request_id || "export") + ".json";
  a.click();
  URL.revokeObjectURL(url);
}

(function init() {
  const isOnline = DASHBOARD_META.mode === "online";
  document.getElementById("modeText").textContent = isOnline ? "在线实时模式 (/dashboard)" : "离线单文件静态报告";
  if (!isOnline) {
    document.getElementById("modeDot").classList.add("offline");
  } else {
    document.getElementById("btnRefresh").style.display = "inline-flex";
    const sel = document.getElementById("sourceSelect");
    sel.style.display = "inline-flex";
    sel.value = currentSource;
  }
  document.getElementById("footerNote").textContent =
    "EchoMind Observability · Step 1 白皮书风 Trace 瀑布流可视化 · 生成时间：" + DASHBOARD_META.generated_at + " · 业务数据完整落盘（凭据底线防护）";
  renderSidebar();
  renderMain();
})();
