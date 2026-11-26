const state = {
  page: "overview",
  transactionOffset: 0,
  transactionDecision: "",
  transactionSearch: "",
  selectedCase: null,
  alertFilter: "",
  assistantMessages: [],
  agentDemoResult: null,
};

const VIEW_MODE_KEY = "sentinelViewMode";

const pageInfo = {
  overview: ["Overview", "OVERVIEW"],
  transactions: ["Transactions", "TRANSACTION EXPLORER"],
  alerts: ["Alerts", "REVIEW QUEUE"],
  cases: ["Investigations", "CASE WORKSPACE"],
  explain: ["Explainability", "MODEL INTERPRETABILITY"],
  "agent-lab": ["Agent Lab", "ORCHESTRATED REVIEW"],
  assistant: ["AI investigator", "EVIDENCE WORKSPACE"],
  model: ["Model performance", "MODEL CARD"],
  reports: ["Reports", "RESEARCH REPORTS"],
  settings: ["Settings", "WORKSPACE SETTINGS"],
};

const $ = (selector, root = document) => root.querySelector(selector);
const byId = (id) => document.getElementById(id);
const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[character]));
const pct = (value, digits = 2) => Number.isFinite(Number(value))
  ? `${(Number(value) * 100).toFixed(digits)}%`
  : "—";
const number = (value) => Number(value || 0).toLocaleString();
const dateTime = (value) => value ? new Date(value).toLocaleString() : "—";

async function api(path, options = {}) {
  const key = sessionStorage.getItem("fraudApiKey");
  const response = await fetch(path, {
    ...options,
    headers: {
      ...(options.body ? { "Content-Type": "application/json" } : {}),
      ...(key ? { "X-API-Key": key } : {}),
      ...(options.headers || {}),
    },
  });
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await response.json() : null;
  if (!response.ok) throw new Error(data?.detail || `Request failed (${response.status})`);
  return data;
}

function showToast(message, isError = false) {
  const toast = byId("toast");
  toast.textContent = message;
  toast.classList.toggle("error", isError);
  toast.classList.remove("hidden");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.classList.add("hidden"), 3600);
}

function setStatus(online, text) {
  const node = byId("api-status");
  node.classList.toggle("offline", !online);
  node.innerHTML = `<i></i>${escapeHtml(text)}`;
}

function applyViewMode(mode) {
  document.body.dataset.viewMode = mode;
  byId("view-mode-button").textContent = mode === "auto"
    ? "View: Auto"
    : `View: ${mode === "mobile" ? "Mobile" : "Desktop"}`;
}

let pendingInstallPrompt = null;

window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  pendingInstallPrompt = event;
  byId("install-app").classList.remove("hidden");
});

window.addEventListener("appinstalled", () => {
  pendingInstallPrompt = null;
  byId("install-app").classList.add("hidden");
  showToast("Sentinel was added to your device.");
});

byId("install-app").addEventListener("click", async () => {
  if (!pendingInstallPrompt) return;
  await pendingInstallPrompt.prompt();
  const { outcome } = await pendingInstallPrompt.userChoice;
  if (outcome === "accepted") byId("install-app").classList.add("hidden");
  pendingInstallPrompt = null;
});

window.addEventListener("offline", () => setStatus(false, "Offline · API unavailable"));
window.addEventListener("online", () => renderPage());

function pageHeading(title, description, action = "") {
  const info = pageInfo[state.page];
  return `<div class="page-heading"><div><span class="eyebrow">${info[1]}</span><h1>${title}</h1><p>${description}</p></div><div class="heading-actions">${action}</div></div>`;
}

function loadAssistantMessages() {
  try {
    const messages = JSON.parse(sessionStorage.getItem("sentinelAssistantMessages") || "[]");
    return Array.isArray(messages)
      ? messages.filter((item) => ["user", "assistant"].includes(item.role)
        && typeof item.content === "string").slice(-8)
      : [];
  } catch (error) {
    console.error("Could not restore investigation conversation:", error);
    return [];
  }
}

function metricCard(label, value, hint, icon) {
  return `<article class="metric-card"><div class="metric-top"><span>${label}</span><span class="metric-icon">${icon}</span></div><strong>${value}</strong><small>${hint}</small></article>`;
}

function updateResearchWarning(model) {
  const metrics = model.test_metrics;
  const lift = Number(metrics.pr_auc_lift_over_prevalence || 0);
  const testedFrauds = Number(metrics.true_positive || 0) + Number(metrics.false_negative || 0);
  byId("research-warning").textContent =
    `Active model trained on ${number(model.dataset_rows)} rows of publisher-stated synthetic data; held-out PR-AUC lift is ${lift.toFixed(2)}× prevalence baseline, with ${number(metrics.true_positive)} of ${number(testedFrauds)} test frauds flagged at the selected threshold. This does not establish real-world accuracy; signals require human review.`;
}

function tableRows(rows, actions = true) {
  if (!rows.length) return '<tr><td colspan="9" class="empty">No transactions match this view yet.</td></tr>';
  return rows.map((row) => {
    const flagged = row.prediction === "review" || row.prediction === 1;
    const payload = row.payload || {};
    const demoSource = ["simulated", "demo_review"].includes(row.source);
    return `<tr>
      <td><button class="table-row-button" data-action="transaction" data-id="${row.id}">TX-${row.id}</button></td>
      <td>${dateTime(row.created_at)}</td><td><span class="badge ${demoSource ? "medium" : "clear"}">${demoSource ? "Demo" : row.source === "manual" ? "Manual" : escapeHtml(row.source)}</span></td>
      <td>${escapeHtml(payload.type || "—")}</td>
      <td>${Number(payload.amount || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
      <td>${pct(row.probability)}</td><td>${row.fuzzy_score == null ? "—" : pct(row.fuzzy_score)} ${row.fuzzy_decision == null ? "" : `<span class="badge ${row.fuzzy_decision ? "review" : "clear"}">${row.fuzzy_decision ? "Fuzzy review" : "Fuzzy routine"}</span>`}</td>
      <td><span class="badge ${flagged ? "review" : "clear"}">${flagged ? "Review" : "Not flagged"}</span></td>
      <td>${actions ? `<button class="text-link" data-action="transaction" data-id="${row.id}">Details →</button>` : ""}</td></tr>`;
  }).join("");
}

function activityChart(activity) {
  if (!activity.length) {
    return '<div class="empty">Activity will appear here after transactions are scored.</div>';
  }
  const maxCount = Math.max(1, ...activity.map((item) => item.scored));
  return `<div class="chart-area">${activity.map((item) => {
    const scoredHeight = Math.max(2, Math.round((item.scored / maxCount) * 100));
    const flaggedHeight = item.scored ? Math.max(1, Math.round((item.flagged / item.scored) * scoredHeight)) : 0;
    return `<div class="chart-column" title="${escapeHtml(item.day)} · ${item.scored} scored · ${item.flagged || 0} flagged">
      <div class="chart-bar-wrap"><div class="chart-bar" style="height:${scoredHeight}%"></div><div class="chart-bar flagged" style="height:${flaggedHeight}%"></div></div>
      <span class="chart-label">${escapeHtml(item.day.slice(5))}</span></div>`;
  }).join("")}</div><div class="chart-legend"><span><i class="legend-dot"></i>Scored</span><span><i class="legend-dot red"></i>Flagged</span></div>`;
}

function classDistribution(metrics) {
  const total = metrics.total_scored || 0;
  const flagged = metrics.flagged || 0;
  const angle = total ? Math.max(1, flagged / total * 360) : 0;
  return `<div class="donut-wrap"><div class="donut" style="background:conic-gradient(#cf6270 0deg,#cf6270 ${angle}deg,#e9eef5 ${angle}deg 360deg)"><div class="donut-label"><strong>${number(total)}</strong><span>scored locally</span></div></div><div class="legend-list"><span><i class="dot fraud"></i>Flagged <b>${number(flagged)}</b></span><span><i class="dot"></i>Not flagged <b>${number(total - flagged)}</b></span></div></div>`;
}

async function loadOverview() {
  const [metrics, transactions, alerts, model, live] = await Promise.all([
    api("/api/metrics"), api("/api/transactions?limit=6"),
    api("/api/alerts?status=open&limit=5"), api("/api/model"),
    api("/api/live/status"),
  ]);
  byId("nav-alert-count").textContent = metrics.open_alerts;
  updateResearchWarning(model);
  const sampleWarning = model.sample_size_warning || model.sample_warning || "";
  return `${pageHeading("Fraud intelligence", "Monitor model-scored transactions and manage review signals.", '<button class="button primary" data-page="transactions">Explore transactions&nbsp; →</button>')}
    <div class="metrics-grid">
      ${metricCard("TRANSACTIONS SCORED", number(metrics.total_scored), "Persisted in the local workspace", "⇄")}
      ${metricCard("FLAGGED FOR REVIEW", number(metrics.flagged), "Model signal · human review required", "⚑")}
      ${metricCard("OPEN ALERTS", number(metrics.open_alerts), "Awaiting investigation", "▤")}
      ${metricCard("ACTIVE MODEL", escapeHtml(model.model_type), escapeHtml(model.model_version), "⌁")}
    </div>
    <section class="panel live-panel">
      <div class="panel-heading"><div><span class="eyebrow">LIVE MONITORING · SYNTHETIC DEMO</span><h2>Transaction stream</h2><p>No live bank or payment network is connected. Demo transactions are generated locally and scored by the active model and fuzzy rules.</p></div><span class="badge ${live.running ? "open" : "medium"}">${live.running ? "Running" : "Stopped"}</span></div>
      <div class="live-controls"><label>Interval<select class="field" id="simulator-interval"><option value="1" ${live.interval_seconds === 1 ? "selected" : ""}>1 second</option><option value="3" ${live.interval_seconds === 3 ? "selected" : ""}>3 seconds</option><option value="5" ${live.interval_seconds === 5 ? "selected" : ""}>5 seconds</option><option value="10" ${live.interval_seconds === 10 ? "selected" : ""}>10 seconds</option></select></label>
      ${live.running ? '<button class="button danger" data-action="stop-simulator">Stop demo feed</button>' : '<button class="button primary" data-action="start-simulator">Start demo feed</button>'}
      <button class="button secondary" data-action="generate-demo-reviews">Generate 5 demo review cases</button>
      <span class="muted">${number(live.simulated_transactions)} demo transactions generated · last event ${dateTime(live.last_simulated_at)}</span></div>
      <p class="muted">Creates locally generated examples only when the active model score meets its unchanged threshold. These are review signals, not confirmed fraud or live activity.</p>
      ${live.last_error ? `<p class="form-message error">${escapeHtml(live.last_error)}</p>` : ""}
      ${live.last_stop_reason ? `<div class="evidence-card alert-stop"><strong>Demo feed paused</strong><br>${escapeHtml(live.last_stop_reason)}${live.last_alert_transaction_id ? ` <button class="text-link" data-action="explain-transaction" data-id="${live.last_alert_transaction_id}">Review TX-${number(live.last_alert_transaction_id)} →</button>` : ""}</div>` : ""}
    </section>
    <div class="overview-grid">
      <section class="panel"><div class="panel-heading"><div><span class="eyebrow">WORKSPACE ACTIVITY</span><h2>Scoring activity</h2><p>Real scored transactions, grouped by local date</p></div><button class="text-link" data-page="transactions">All transactions →</button></div>${activityChart(metrics.daily_activity || [])}</section>
      <section class="panel"><div class="panel-heading"><div><span class="eyebrow">SCORING OUTCOMES</span><h2>Local review distribution</h2><p>Counts from this workspace only</p></div></div>${classDistribution(metrics)}</section>
    </div>
    <div class="lower-grid">
      <section class="panel"><div class="panel-heading"><div><span class="eyebrow">LATEST SCORES</span><h2>Recent transactions</h2></div><button class="text-link" data-page="transactions">View explorer →</button></div><div class="table-wrap"><table><thead><tr><th>Transaction</th><th>Scored at</th><th>Source</th><th>Type</th><th>Amount</th><th>Model</th><th>Fuzzy</th><th>Model decision</th><th></th></tr></thead><tbody>${tableRows(transactions)}</tbody></table></div></section>
      <section class="panel"><div class="panel-heading"><div><span class="eyebrow">NEEDS ATTENTION</span><h2>Open review alerts</h2></div><button class="text-link" data-page="alerts">All alerts →</button></div>${alerts.length ? `<div class="case-list">${alerts.map((alert) => `<button class="case-item" data-action="transaction" data-id="${alert.transaction_id}"><strong>Alert #${alert.id} <span class="badge open">Open</span></strong><small>TX-${alert.transaction_id} · ${pct(alert.probability)} risk · ${dateTime(alert.created_at)}</small></button>`).join("")}</div>` : '<div class="empty">No open alerts have been created.</div>'}</section>
    </div>
    <p class="muted">Model: ${escapeHtml(model.model_type)} · ${escapeHtml(sampleWarning)} All outputs are research signals, not proof of fraud.</p>`;
}

async function loadTransactions() {
  const query = new URLSearchParams({ limit: "25", offset: String(state.transactionOffset) });
  if (state.transactionDecision) query.set("decision", state.transactionDecision);
  if (state.transactionSearch) query.set("search", state.transactionSearch);
  const rows = await api(`/api/transactions?${query}`);
  return `${pageHeading("Transaction explorer", "Search scored transactions, inspect risk scores, and open model explanations.", '<button class="button secondary" data-action="new-score">＋ Score transaction</button>')}
    <section class="panel">
      <form id="transaction-filter" class="filter-bar">
        <input class="search-field" name="search" placeholder="Search transaction ID or transaction fields…" value="${escapeHtml(state.transactionSearch)}">
        <select class="field" name="decision"><option value="">All outcomes</option><option value="review" ${state.transactionDecision === "review" ? "selected" : ""}>Review signal</option><option value="not_flagged" ${state.transactionDecision === "not_flagged" ? "selected" : ""}>Not flagged</option></select>
        <button class="button secondary" type="submit">Apply filters</button>
        <button class="button ghost" type="button" data-action="clear-transaction-filters">Clear</button>
      </form>
      <div class="table-wrap"><table><thead><tr><th>Transaction</th><th>Scored at</th><th>Source</th><th>Type</th><th>Amount</th><th>Model</th><th>Fuzzy</th><th>Model decision</th><th></th></tr></thead><tbody>${tableRows(rows)}</tbody></table></div>
      <div class="table-meta"><span>Showing ${rows.length ? state.transactionOffset + 1 : 0}–${state.transactionOffset + rows.length} · data returned by API</span><div class="pager"><button class="button secondary small" data-action="transaction-page" data-offset="${Math.max(0, state.transactionOffset - 25)}" ${state.transactionOffset === 0 ? "disabled" : ""}>← Previous</button><button class="button secondary small" data-action="transaction-page" data-offset="${state.transactionOffset + 25}" ${rows.length < 25 ? "disabled" : ""}>Next →</button></div></div>
    </section>
    <details class="panel score-disclosure" id="score-panel"><summary><span><span class="eyebrow">MODEL INFERENCE</span><strong>Score a new transaction</strong></span><span class="muted">Uses the active trained pipeline</span></summary><div class="disclosure-content">${scoreFormMarkup()}</div></details>`;
}

async function loadAlerts() {
  const query = new URLSearchParams({ limit: "100" });
  if (state.alertFilter) query.set("status", state.alertFilter);
  const alerts = await api(`/api/alerts?${query}`);
  return `${pageHeading("Alerts", "Review model-flagged transactions. Signals require independent human assessment.", "")}
    <section class="panel">
      <div class="filter-bar"><span class="muted">Filter queue</span><select class="field" id="alert-filter"><option value="" ${!state.alertFilter ? "selected" : ""}>All alerts</option><option value="open" ${state.alertFilter === "open" ? "selected" : ""}>Open</option><option value="resolved" ${state.alertFilter === "resolved" ? "selected" : ""}>Resolved</option></select><span class="muted">${alerts.length} alert${alerts.length === 1 ? "" : "s"}</span><button class="button secondary small" data-action="generate-demo-reviews">Generate demo cases</button></div>
      <div class="table-wrap"><table><thead><tr><th>Alert</th><th>Transaction</th><th>Source</th><th>Type</th><th>Amount</th><th>Model score</th><th>Fuzzy</th><th>Created</th><th>Status</th><th>Action</th></tr></thead><tbody>${alerts.length ? alerts.map((alert) => `<tr><td>AL-${alert.id}</td><td><button class="table-row-button" data-action="transaction" data-id="${alert.transaction_id}">TX-${alert.transaction_id}</button></td><td>${["simulated", "demo_review"].includes(alert.source) ? "Demo" : "Manual"}</td><td>${escapeHtml(alert.payload.type)}</td><td>${Number(alert.payload.amount).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td><td>${pct(alert.probability)}</td><td>${pct(alert.fuzzy_score)}</td><td>${dateTime(alert.created_at)}</td><td><span class="badge ${alert.status === "open" ? "open" : "resolved"}">${escapeHtml(alert.status)}</span></td><td>${alert.status === "open" ? `<button class="button secondary small" data-action="open-case" data-alert="${alert.id}">Start investigation</button>` : '<span class="muted">Closed</span>'}</td></tr>`).join("") : '<tr><td colspan="10" class="empty">No alert records for this filter.</td></tr>'}</tbody></table></div>
    </section>`;
}

async function loadCases() {
  const cases = await api("/api/cases");
  const selected = state.selectedCase ? cases.find((item) => item.id === state.selectedCase) : cases[0];
  if (!selected) {
    return `${pageHeading("Investigation workspace", "Create a case from an open alert, then capture review notes and disposition.", "")}<section class="panel empty">There are no investigation cases yet. Open Alerts and select “Start investigation” to create a case.</section>`;
  }
  state.selectedCase = selected.id;
  const detail = await api(`/api/cases/${selected.id}`);
  return `${pageHeading("Investigation workspace", "Track review notes and resolution against the transaction that generated the alert.", "")}
    <div class="case-layout"><section class="panel"><div class="panel-heading"><div><span class="eyebrow">CASE QUEUE</span><h2>${cases.length} case${cases.length === 1 ? "" : "s"}</h2></div></div><div class="case-list">${cases.map((item) => `<button class="case-item ${item.id === selected.id ? "selected" : ""}" data-action="select-case" data-id="${item.id}"><strong>Case #${item.id} <span class="badge ${item.status === "resolved" ? "resolved" : "open"}">${escapeHtml(item.status)}</span></strong><small>Alert #${item.alert_id} · TX-${item.transaction_id}<br>${dateTime(item.updated_at)}</small></button>`).join("")}</div></section>
    <section class="panel case-detail"><div class="panel-heading"><div><span class="eyebrow">CASE #${detail.id} · ALERT #${detail.alert_id}</span><h2>Transaction TX-${detail.transaction_id}</h2><p>Opened ${dateTime(detail.created_at)} · ${pct(detail.probability)} model score</p></div><span class="badge ${detail.status === "resolved" ? "resolved" : "open"}">${escapeHtml(detail.status)}</span></div>
      ${assessmentMarkup(detail.assessment)}
      ${agentWorkflowMarkup(detail.agent_workflow)}
      <div class="evidence-card"><strong>Separate fuzzy triage heuristic</strong><br>${pct(detail.fuzzy.score)} · ${escapeHtml(detail.fuzzy.decision)}. This is a rule-based heuristic score, not another probability and not evidence of fraud.</div>
      <div class="panel-heading" style="margin-top:18px"><div><span class="eyebrow">INVESTIGATION NOTES</span><h2>Case activity</h2></div></div>
      <div class="note-list">${detail.notes.length ? detail.notes.map((note) => `<div class="note">${escapeHtml(note.note)}<small>${dateTime(note.created_at)}</small></div>`).join("") : '<p class="muted">No notes have been recorded for this case.</p>'}</div>
      ${detail.status === "resolved" ? `<div class="evidence-card"><strong>Resolution</strong><br>${escapeHtml(detail.resolution || "No resolution details provided.")}</div>` : `<form id="case-note-form" class="stack-form"><label>Add a review note<textarea name="note" class="field" required maxlength="10000" placeholder="Record evidence reviewed, context, or next steps…"></textarea></label><button class="button secondary" type="submit">Add note</button></form><form id="resolve-case-form" class="stack-form" style="margin-top:14px"><label>Resolution summary<input class="field" name="resolution" maxlength="2000" placeholder="Required to close the case" required></label><button class="button danger" type="submit">Resolve case</button></form>`}
    </section></div>`;
}

function featureBars(features, limit = 12) {
  if (!features?.length) return '<p class="empty">No feature contributions available.</p>';
  const rows = features.slice(0, limit);
  const maxValue = Math.max(1e-12, ...rows.map((item) => Math.abs(item.value ?? item.importance)));
  return `<div class="bar-list">${rows.map((item) => {
    const value = item.value ?? item.importance;
    const width = Math.max(1, Math.abs(value) / maxValue * 100);
    const contribution = item.value !== undefined;
    const label = item.label || item.feature;
    return `<div class="bar-item"><span title="${escapeHtml(item.feature)}">${escapeHtml(label)}</span><div class="bar-track"><div class="bar-fill ${value < 0 ? "negative" : ""}" style="width:${width}%"></div></div><span class="contribution-value">${contribution ? Number(value).toFixed(4) : Number(value).toFixed(3)}</span></div>`;
  }).join("")}</div>`;
}

function assessmentMarkup(assessment) {
  if (!assessment) return "";
  const facts = assessment.transaction_facts.map((fact) => {
    const value = typeof fact.value === "number"
      ? fact.value.toLocaleString(undefined, { maximumFractionDigits: 4 })
      : fact.value;
    return `<div class="info-item"><span>${escapeHtml(fact.label)}</span><strong>${escapeHtml(value)}</strong></div>`;
  }).join("");
  const guidance = assessment.rbi_guidance;
  const checklist = assessment.review_checklist
    .map((item) => `<li>${escapeHtml(item)}</li>`).join("");
  const missingContext = assessment.missing_context
    .map((item) => `<li>${escapeHtml(item)}</li>`).join("");
  const positive = assessment.positive_factors.length
    ? featureBars(assessment.positive_factors, 5)
    : '<p class="muted">No positive individual contribution was identified.</p>';
  const negative = assessment.negative_factors.length
    ? featureBars(assessment.negative_factors, 5)
    : '<p class="muted">No negative individual contribution was identified.</p>';
  return `<section class="evidence-card">
    <strong>Transaction details and review rationale</strong>
    <div class="info-grid"><div class="info-item"><span>Model score</span><strong>${pct(assessment.probability)}</strong></div><div class="info-item"><span>Review threshold</span><strong>${pct(assessment.threshold)}</strong></div><div class="info-item"><span>Distance from threshold</span><strong>${Number(assessment.margin_percentage_points).toFixed(2)} percentage points</strong></div><div class="info-item"><span>Decision</span><strong>${escapeHtml(assessment.decision === "review" ? "Manual review signal" : "Below review threshold")}</strong></div></div>
    <div class="info-grid">${facts}</div>
    <p><strong>${escapeHtml(assessment.decision_reason)}</strong></p>
    <p>${escapeHtml(assessment.factor_reason)} ${escapeHtml(assessment.factor_note)}</p>
    <div class="info-grid"><div class="info-item"><span>Record source</span><strong>${escapeHtml(assessment.source_label)}</strong></div><div class="info-item"><span>Recorded</span><strong>${dateTime(assessment.created_at)}</strong></div><div class="info-item"><span>Model</span><strong>${escapeHtml(assessment.model_type)}</strong></div><div class="info-item"><span>Model version</span><strong>${escapeHtml(assessment.model_version)}</strong></div></div>
    <h3>Factors pushing score upward</h3>${positive}
    <h3>Factors pushing score downward</h3>${negative}
    <p><strong>Validation limitation:</strong> ${escapeHtml(assessment.model_limitations)}</p>
    <h3>Information not available to this score</h3><ul>${missingContext}</ul>
    <h3>Recommended human-review checks</h3><ol>${checklist}</ol>
    <h3>RBI reference and scope</h3>
    <p><a href="${escapeHtml(guidance.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(guidance.title)}</a> · ${escapeHtml(guidance.published)}</p>
    <p>${escapeHtml(guidance.applicability)}</p>
    <ul>${guidance.alignment.map((item) => `<li><strong>Section ${escapeHtml(item.section)}:</strong> ${escapeHtml(item.practice)}</li>`).join("")}</ul>
    <p><strong>${escapeHtml(guidance.model_threshold_note)}</strong></p>
    <p>${escapeHtml(guidance.disclaimer)}</p>
  </section>`;
}

function agentWorkflowMarkup(workflow) {
  if (!workflow) return "";
  const agents = workflow.agents.map((agent) => {
    const agentStatus = agent.forecastability
      ? "conditional scenarios"
      : (agent.status || "complete").replaceAll("_", " ");
    const findings = agent.findings?.map((item) => `<li>${escapeHtml(item)}</li>`).join("") || "";
    const evidence = agent.evidence?.map((item) => `<li>${escapeHtml(item)}</li>`).join("") || "";
    const unknowns = agent.unknowns?.map((item) => `<li>${escapeHtml(item)}</li>`).join("") || "";
    const citations = agent.citations?.map((item) => `<p class="agent-citation"><strong>[Source ${escapeHtml(item.document_id)}] ${escapeHtml(item.source)}</strong><br>${escapeHtml(item.excerpt)}</p>`).join("") || "";
    const scenarios = agent.scenarios?.map((item) => `<p class="agent-citation"><strong>${escapeHtml(item.condition)}</strong><br>${escapeHtml(item.possible_next_event)}<br><strong>Check:</strong> ${escapeHtml(item.check)}</p>`).join("") || "";
    return `<article class="agent-result"><div class="setting-row"><strong>${escapeHtml(agent.name)}</strong><span class="badge medium">${escapeHtml(agentStatus)}</span></div>${agent.finding ? `<p>${escapeHtml(agent.finding)}</p>` : ""}${agent.rationale ? `<p>${escapeHtml(agent.rationale)}</p>` : ""}${findings ? `<ul>${findings}</ul>` : ""}${evidence ? `<h4>Basis</h4><ul>${evidence}</ul>` : ""}${unknowns ? `<h4>Unknown context</h4><ul>${unknowns}</ul>` : ""}${agent.limitations ? `<p class="muted">${escapeHtml(agent.limitations)}</p>` : ""}${citations}${scenarios}</article>`;
  }).join("");
  const actions = workflow.recommended_actions.map((item) => `<li><strong>${escapeHtml(item.priority)}</strong> · ${escapeHtml(item.action)} <span class="muted">(${escapeHtml(item.owner)}${item.alert_id ? ` · alert ${escapeHtml(item.alert_id)}` : ""})</span></li>`).join("");
  return `<section class="evidence-card agent-workflow"><div class="panel-heading"><div><span class="eyebrow">COORDINATED REVIEW</span><h3>Agent workflow · ${escapeHtml(workflow.decision.replaceAll("_", " "))}</h3><p>${escapeHtml(workflow.summary)}</p></div><span class="badge ${workflow.alert.created ? "open" : "medium"}">${workflow.alert.created ? `ALERT #${escapeHtml(workflow.alert.alert_id)} · ${escapeHtml(workflow.alert.status)}` : "NO ALERT"}</span></div><p class="muted">${escapeHtml(workflow.mode)} · ${escapeHtml(workflow.source_context)}</p><div class="agent-grid">${agents}</div><h4>Recommended human actions</h4><ol>${actions}</ol><p class="muted">${escapeHtml(workflow.decision_boundary)}</p></section>`;
}

function agentPipelineMarkup(transaction) {
  const workflow = transaction?.agent_workflow;
  const specialistCount = workflow?.agents.length ?? 4;
  const citationCount = workflow?.agents.find((agent) => agent.name === "Policy evidence reviewer")?.citations.length ?? 0;
  const scenarioCount = workflow?.agents.find((agent) => agent.name === "Conditional scenario planner")?.scenarios.length ?? 3;
  const actions = workflow?.recommended_actions.length ?? "human-reviewed";
  const score = transaction ? `${pct(transaction.probability)} model score · ${pct(transaction.threshold)} threshold` : "Model score and explanation";
  const input = transaction ? `TX-${transaction.id} · ${escapeHtml(transaction.payload.type)} · ${Number(transaction.payload.amount).toLocaleString(undefined, { maximumFractionDigits: 2 })}` : "Transaction snapshot · no account identifiers";
  const outcome = workflow?.alert.created
    ? `Alert #${workflow.alert.alert_id} created · ${actions} actions`
    : workflow ? `No alert created · ${actions} actions` : "Alert routing · human-owned actions";
  return `<div class="agent-flow" aria-label="Agent workflow stages">
    <article class="agent-flow-step"><span>01 · SCORE</span><strong>${input}</strong><small>${score}</small></article>
    <article class="agent-flow-step"><span>02 · SPECIALIST REVIEW</span><strong>${specialistCount} focused reviewers</strong><small>Model explanation · input context · policy evidence · scenario planning</small></article>
    <article class="agent-flow-step"><span>03 · EVIDENCE HANDOFF</span><strong>${citationCount} cited sources · ${scenarioCount} scenarios</strong><small>Findings, unknowns, and conditional next checks are kept distinct</small></article>
    <article class="agent-flow-step"><span>04 · COORDINATOR</span><strong>${escapeHtml(outcome)}</strong><small>Recommendations only; no automated adverse action</small></article>
  </div>`;
}

async function loadAgentLab() {
  const transaction = state.agentDemoResult;
  return `${pageHeading("Agent orchestration lab", "Watch one transaction move through explainable review roles, policy evidence, and human-controlled next steps.", "")}
    <section class="panel agent-lab-panel"><div class="panel-heading"><div><span class="eyebrow">LIVE WORKFLOW MAP</span><h2>${transaction ? `Transaction TX-${transaction.id}` : "Four reviewers, one coordinated handoff"}</h2><p>Deterministic, evidence-bounded coordination. No independent LLM claims or autonomous financial actions.</p></div>${transaction ? `<span class="badge ${transaction.agent_workflow.alert.created ? "open" : "medium"}">${transaction.agent_workflow.alert.created ? `ALERT #${transaction.agent_workflow.alert.alert_id} · ${escapeHtml(transaction.agent_workflow.alert.status)}` : "NO ALERT"}</span>` : '<span class="badge medium">DEMO READY</span>'}</div>
      ${agentPipelineMarkup(transaction)}
      <div class="agent-lab-toolbar"><span class="muted">The demo creates one synthetic transaction only when it crosses the active model threshold.</span><button class="button secondary" data-action="run-agent-demo">${transaction ? "Run another demo" : "Start walkthrough"}</button></div>
    </section>
    ${transaction ? `<section class="panel"><div class="panel-heading"><div><span class="eyebrow">INPUT SNAPSHOT</span><h2>${escapeHtml(transaction.source)} · ${escapeHtml(transaction.model_version)}</h2><p>TX-${transaction.id} · ${escapeHtml(transaction.payload.type)} · amount ${Number(transaction.payload.amount).toLocaleString(undefined, { maximumFractionDigits: 2 })} · origin balance ${Number(transaction.payload.oldbalanceOrg).toLocaleString(undefined, { maximumFractionDigits: 2 })} · destination balance ${Number(transaction.payload.oldbalanceDest).toLocaleString(undefined, { maximumFractionDigits: 2 })}</p></div></div>${agentWorkflowMarkup(transaction.agent_workflow)}</section>` : `<section class="panel agent-lab-empty"><span class="eyebrow">DEMONSTRATION</span><h2>Start with a synthetic review signal</h2><p class="muted">The walkthrough will display the actual model score, explanation inputs, retrieved playbook excerpts, role-by-role findings, and human review actions. It will not use or imitate live customer activity.</p></section>`}`;
}

function scoreFormMarkup() {
  return `<form id="score-form" class="form-grid">
    <label>Transaction step<input name="step" type="number" min="0" value="100" required></label>
    <label>Transaction type<select name="type" required><option>PAYMENT</option><option>TRANSFER</option><option>CASH_OUT</option><option>CASH_IN</option><option>DEBIT</option></select></label>
    <label>Amount<input name="amount" type="number" min="0" step="any" placeholder="0.00" required></label>
    <label>Origin balance before transaction<input name="oldbalanceOrg" type="number" min="0" step="any" placeholder="0.00" required></label>
    <label>Destination balance before transaction<input name="oldbalanceDest" type="number" min="0" step="any" placeholder="0.00" required></label>
    <div class="form-action"><button class="button primary" type="submit">Score with active model →</button><span class="form-message" id="score-message"></span></div></form><div id="score-result"></div>`;
}

async function loadExplainability() {
  const txId = new URLSearchParams(location.hash.split("?")[1] || "").get("transaction");
  const body = txId ? await api(`/api/transactions/${encodeURIComponent(txId)}`) : null;
  return `${pageHeading("Explainability laboratory", "Inspect transaction-level feature contributions from the exact model used for its score.", "")}
    <div class="split-layout"><section class="panel"><div class="panel-heading"><div><span class="eyebrow">TRANSACTION EXPLANATION</span><h2>Load a scored transaction</h2><p>Explanations are generated from the persisted model version and transaction input.</p></div></div>
      <form id="explanation-form" class="filter-bar"><input class="field" name="transaction_id" type="number" min="1" placeholder="Transaction ID" value="${escapeHtml(txId || "")}" required><button class="button primary" type="submit">Load explanation</button></form>
      ${body ? `<div class="result-card"><div class="result-top"><strong class="risk-number">${pct(body.probability)}</strong><span class="badge ${body.prediction ? "review" : "clear"}">${body.prediction ? "Review signal" : "Not flagged"}</span><span class="muted">TX-${body.id} · ${escapeHtml(body.model_version)}</span></div><p class="muted">${escapeHtml(body.explanation.method)} · ${escapeHtml(body.explanation.output_space)}. ${escapeHtml(body.explanation.interpretation_note)}</p>${assessmentMarkup(body.assessment)}${agentWorkflowMarkup(body.agent_workflow)}<h3>All model feature contributions</h3>${featureBars(body.explanation.feature_contributions, 12)}<p><button class="text-link" data-action="waterfall" data-id="${body.id}">Download visualization ↓</button></p></div>` : '<div class="empty">Enter a scored transaction ID to load its actual prediction and explanation.</div>'}
    </section><section class="panel"><span class="eyebrow">HOW TO READ</span><h2>Model contribution guide</h2><p class="muted">Positive contributions push the model score toward the fraud class; negative contributions push it away. Values describe this model’s output for this input—they do not establish cause, intent, or wrongdoing.</p><div class="evidence-card"><strong>Features provided to the model</strong><br>Step, transaction type, amount, pre-transaction origin and destination balances, and derived ratios/discrepancy features.</div><div class="evidence-card"><strong>Excluded inputs</strong><br>Account IDs are not numeric features. The primary pipeline also excludes <code>isFlaggedFraud</code> and post-transaction balances to reduce leakage.</div></section></div>`;
}

async function loadAssistant() {
  const transactionId = new URLSearchParams(location.hash.split("?")[1] || "").get("transaction");
  const intelligence = await api("/api/intelligence/status");
  return `${pageHeading("AI investigator", "Retrieve approved policy and case evidence. Optional local Ollama summaries require manual review.", "")}
    <div class="split-layout"><section class="panel"><div class="panel-heading"><div><span class="eyebrow">GROUNDED CONVERSATION</span><h2>Ask about a transaction or policy</h2><p>Answers use retrieved playbook citations. Model explanations are not proof of fraud; verify findings independently.</p></div><button class="button ghost" data-action="clear-chat">Clear conversation</button></div>
      <div id="assistant-thread" class="assistant-thread" aria-live="polite">${state.assistantMessages.map((message) => `<article class="chat-message ${message.role}"><strong>${message.role === "assistant" ? "Investigator assistant" : "You"}</strong><p>${escapeHtml(message.content)}</p></article>`).join("") || '<div class="empty">Ask a question to begin. A sample review playbook is available as retrieval context.</div>'}</div>
      <form id="investigate-form" class="stack-form"><label>Follow-up question<input name="question" required maxlength="4000" placeholder="Why was this transaction flagged? What else should I verify?"></label><label>Transaction ID (optional)<input class="field" type="number" name="transaction_id" min="1" value="${escapeHtml(transactionId || "")}" placeholder="Include a transaction to retrieve its model explanation"></label><button class="button primary" type="submit">Ask investigator →</button></form><div id="investigation-result"></div>
    </section><section class="panel"><div class="panel-heading"><div><span class="eyebrow">KNOWLEDGE BASE</span><h2>Add an approved source</h2><p>Only ingest material you are authorized to store in this local workspace.</p></div></div>
      <form id="document-form" class="stack-form"><label>Source title<input name="source" required maxlength="256" placeholder="Fraud review policy v1"></label><label>Document text<textarea name="content" required minlength="30" maxlength="100000" placeholder="Paste approved policy or case text…"></textarea></label><button class="button secondary" type="submit">Add source to local index</button><span id="document-message" class="form-message"></span></form>
      <div class="evidence-card"><strong>Grounded RAG status</strong><br>${escapeHtml(intelligence.retrieval)} · ${number(intelligence.document_count)} stored sources, including the clearly labeled sample financial-crime playbook and fictional case examples.<br>Local LLM: ${intelligence.llm_enabled ? `${escapeHtml(intelligence.llm_model)} · ${escapeHtml(intelligence.llm_status)}` : "disabled; set USE_OLLAMA=true and run Ollama locally to enable generated conversation"}. Transaction-linked deterministic explanations and cited retrieval remain available without the LLM.</div>
    </section></div>`;
}

async function loadModel() {
  const [model, importance] = await Promise.all([api("/api/model"), api("/api/model/importance")]);
  const metrics = model.test_metrics;
  const lift = Number(metrics.pr_auc_lift_over_prevalence || 0);
  const trainDistribution = model.class_distribution?.train;
  const fraudCount = trainDistribution?.fraud ?? model.partition_fraud_counts?.train;
  const nonFraudCount = trainDistribution?.non_fraud;
  const fraudPercent = trainDistribution?.fraud_percent
    ?? (model.partition_rows?.train && fraudCount != null
      ? (Number(fraudCount) / Number(model.partition_rows.train)) * 100
      : null);
  const augmentation = model.training_augmentation || {};
  const augmentationSummary = Number(augmentation.generated_fraud_rows || 0) > 0
    ? `${number(augmentation.generated_fraud_rows)} perturbed training fraud rows generated${augmentation.maximum_negative_to_positive_ratio ? ` (target 1:${number(augmentation.maximum_negative_to_positive_ratio)})` : ""}. Validation and test rows were not augmented.`
    : "No synthetic training rows were generated for the selected model.";
  updateResearchWarning(model);
  const sampleWarning = model.sample_size_warning || model.sample_warning || "";
  const metricPairs = [
    ["Accuracy", pct(metrics.accuracy)], ["Balanced accuracy", pct(metrics.balanced_accuracy)],
    ["Matthews correlation", Number(metrics.matthews_correlation || 0).toFixed(4)],
    ["Precision", pct(metrics.precision)], ["Recall", pct(metrics.recall)],
    ["F1 score", pct(metrics.f1)], ["PR-AUC", Number(metrics.pr_auc).toFixed(4)],
    ["Fraud prevalence baseline", Number(metrics.fraud_prevalence_baseline_pr_auc || 0).toFixed(4)],
    ["PR-AUC lift over baseline", `${Number(metrics.pr_auc_lift_over_prevalence || 0).toFixed(2)}×`],
    ["ROC-AUC", Number(metrics.roc_auc).toFixed(4)], ["False-positive rate", pct(metrics.false_positive_rate)],
    ["False negatives", number(metrics.false_negative)], ["False positives", number(metrics.false_positive)],
  ];
  return `${pageHeading("Model performance", "Evaluation from the chronological held-out test split. Metrics are real; this sample is not production-ready.", "")}
    <section class="panel" style="margin-bottom:13px"><div class="panel-heading"><div><span class="eyebrow">ACTIVE MODEL</span><h2>${escapeHtml(model.model_type)} · ${escapeHtml(model.model_version)}</h2><p>Trained ${dateTime(model.trained_at_utc)} on ${number(model.dataset_rows)} rows (${number(model.dataset_fraud_count)} fraud examples)</p></div><span class="badge medium">Research only</span></div>
      <div class="metric-cards-small">${metricPairs.map(([label, value]) => `<div class="metric-mini"><span>${label}</span><strong>${value}</strong></div>`).join("")}</div>
      <div class="info-grid"><div class="info-item"><span>Split method</span><strong>${escapeHtml(model.split_strategy)}</strong></div><div class="info-item"><span>Imbalance handling</span><strong>${escapeHtml(model.imbalance_strategy)}</strong></div><div class="info-item"><span>Threshold selection</span><strong>${escapeHtml(model.threshold_selection.selection_rule)}</strong></div><div class="info-item"><span>Validation threshold</span><strong>${pct(model.threshold_selection.validation_threshold)}</strong></div><div class="info-item"><span>Dataset sampling</span><strong>${escapeHtml(model.sampling_strategy || "Not recorded")}</strong></div><div class="info-item"><span>Source shards</span><strong>${model.source_shard_count == null ? "Not recorded" : number(model.source_shard_count)}</strong></div></div>
      <div class="evidence-card"><strong>Training class imbalance</strong><br>${fraudCount == null ? "Class counts not recorded in this model artifact." : `${number(fraudCount)} fraud (${Number(fraudPercent).toFixed(4)}%)${nonFraudCount == null ? "" : ` · ${number(nonFraudCount)} non-fraud`}`}<br>${escapeHtml(model.imbalance_strategy_selection || "Current artifact records its imbalance method but does not include a validation comparison of weighting strategies.")}<br>${escapeHtml(augmentationSummary)}</div>
      <div class="evidence-card"><strong>Test confusion matrix</strong><br>True negatives: ${number(metrics.true_negative)} · False positives: ${number(metrics.false_positive)}<br>False negatives: ${number(metrics.false_negative)} · True positives: ${number(metrics.true_positive)}</div>
      <div class="evidence-card"><strong>Held-out utility check</strong><br>${number(metrics.true_positive)} of ${number(metrics.true_positive + metrics.false_negative)} test frauds were flagged at the validation-selected threshold. PR-AUC lift was ${lift.toFixed(2)}× the prevalence baseline${lift <= 1 ? ", indicating no improvement over baseline" : ", which is not evidence of useful real-world performance"}. Do not use for operational decisions.</div>
      <p class="muted">${escapeHtml(model.dataset_characterization || "Publisher describes the dataset as synthetic.")} ${escapeHtml(sampleWarning)} PR-AUC lift compares model average precision with the observed test fraud prevalence; a lift near 1 indicates little ranking skill. Do not use for automated decisions.</p>
    </section>
    <div class="overview-grid"><section class="panel"><div class="panel-heading"><div><span class="eyebrow">GLOBAL FEATURE IMPORTANCE</span><h2>${escapeHtml(importance.method)}</h2><p>Importance is model-specific, not causal, and does not show per-transaction effects.</p></div></div>${featureBars(importance.features, 15)}</section>
    <section class="panel"><span class="eyebrow">FEATURE GOVERNANCE</span><h2>Model input policy</h2><p class="muted">${escapeHtml(model.feature_policy)}</p><div class="evidence-card"><strong>Inputs used</strong><br>${model.features.map(escapeHtml).join(", ")}</div><div class="evidence-card"><strong>Excluded</strong><br>${model.excluded_columns.map(escapeHtml).join(", ")}</div></section></div>`;
}

async function loadReports() {
  const [report, audit] = await Promise.all([api("/api/reports"), api("/api/audit?limit=10")]);
  const datasetRows = report.dataset_summary || [];
  const datasetMetrics = datasetRows.map((row) => `<tr><td>${escapeHtml(row.metric)}</td><td>${escapeHtml(row.value)}</td></tr>`).join("");
  return `${pageHeading("Reports", "Dataset profile and model evaluation artifacts generated by the current research run.", "")}
    <div class="overview-grid"><section class="panel"><div class="panel-heading"><div><span class="eyebrow">DATASET PROFILE</span><h2>Imported training sample</h2></div></div><div class="table-wrap"><table><thead><tr><th>Measure</th><th>Observed value</th></tr></thead><tbody>${datasetMetrics || '<tr><td colspan="2" class="empty">Dataset summary CSV has not been generated.</td></tr>'}</tbody></table></div><p class="muted">These values describe the imported sample only. They are not inferred or extrapolated to the full dataset.</p></section>
    <section class="panel"><div class="panel-heading"><div><span class="eyebrow">AVAILABLE FILES</span><h2>Generated reports</h2></div></div>${report.available_reports.map((name) => `<div class="setting-row"><span>${escapeHtml(name)}</span><button class="text-link" data-action="download-report" data-filename="${escapeHtml(name)}">Download CSV ↓</button></div>`).join("")}<div class="setting-row"><span>Model evaluation</span><button class="text-link" data-action="download-report" data-filename="model_evaluation.json">Download JSON ↓</button></div><div class="evidence-card">Evaluation report is also available from the Model performance page and the local API.</div></section></div>
    <section class="panel"><div class="panel-heading"><div><span class="eyebrow">AUDIT TRAIL</span><h2>Recent workspace events</h2><p>Locally persisted actions; transaction account identifiers are excluded.</p></div></div><div class="table-wrap"><table><thead><tr><th>Time</th><th>Action</th><th>Entity</th><th>Reference</th></tr></thead><tbody>${audit.length ? audit.map((event) => `<tr><td>${dateTime(event.created_at)}</td><td>${escapeHtml(event.action)}</td><td>${escapeHtml(event.entity_type)}</td><td>${escapeHtml(event.entity_id ?? "—")}</td></tr>`).join("") : '<tr><td colspan="4" class="empty">No audit events recorded yet.</td></tr>'}</tbody></table></div></section>`;
}

async function loadSettings() {
  const [health, model, metrics] = await Promise.all([api("/api/health"), api("/api/model"), api("/api/metrics")]);
  return `${pageHeading("Workspace settings", "Local service status, access key, and research configuration.", "")}
    <div class="settings-grid"><section class="panel"><span class="eyebrow">SERVICE & ACCESS</span><h2>Connection</h2>
      <div class="setting-row"><span>API service</span><strong>${health.model_available ? "Available" : "Model not trained"}</strong></div>
      <div class="setting-row"><span>Storage</span><strong>Local SQLite</strong></div>
      <div class="setting-row"><span>API key requirement</span><strong>${sessionStorage.getItem("fraudApiKey") ? "Key configured in session" : "Not enabled by server"}</strong></div>
      <form id="settings-key-form" class="stack-form" style="margin-top:14px"><label>Session API key<input name="api_key" type="password" autocomplete="off" placeholder="Enter key if server requires one"></label><div style="display:flex;gap:8px"><button class="button primary" type="submit">Save for this browser session</button><button class="button secondary" type="button" data-action="clear-key">Clear key</button></div></form>
    </section><section class="panel"><span class="eyebrow">TRAINED ARTIFACT</span><h2>Model configuration</h2>
      <div class="setting-row"><span>Version</span><strong>${escapeHtml(model.model_version)}</strong></div>
      <div class="setting-row"><span>Classifier</span><strong>${escapeHtml(model.model_type)}</strong></div>
      <div class="setting-row"><span>Training sample rows</span><strong>${number(model.dataset_rows)}</strong></div>
      <div class="setting-row"><span>Training fraud rows</span><strong>${number(model.dataset_fraud_count)}</strong></div>
      <div class="setting-row"><span>Decision threshold</span><strong>${pct(model.threshold_selection.validation_threshold)}</strong></div>
      <div class="setting-row"><span>Local assessments</span><strong>${number(metrics.total_scored)}</strong></div>
    </section><section class="panel"><span class="eyebrow">PRIVACY & LIMITATIONS</span><h2>Research safeguards</h2>
      <div class="evidence-card">Account IDs are not used as model features and are not persisted in scored transaction payloads. The app is designed for localhost use. It does not include an identity provider or role-based permissions.</div>
      <div class="evidence-card">Model quality on the current sample is weak. Do not use to decline transactions or make accusations. Require independent evidence and authorized human review.</div>
    </section><section class="panel"><span class="eyebrow">MODEL INPUT CONTRACT</span><h2>Expected transaction fields</h2><p class="muted">Step, type, amount, oldbalanceOrg, oldbalanceDest. Account identifiers are excluded from scoring.</p><button class="button secondary" data-page="model">Review model card →</button></section></div>`;
}

async function renderPage(page = state.page) {
  if (!pageInfo[page]) page = "overview";
  state.page = page;
  document.querySelectorAll("[data-page]").forEach((button) => {
    button.classList.toggle("active", button.dataset.page === page);
  });
  $(".sidebar").classList.remove("mobile-open");
  const menuToggle = $('[data-action="toggle-menu"]');
  if (menuToggle) menuToggle.setAttribute("aria-expanded", "false");
  byId("page-crumb").textContent = pageInfo[page][0];
  byId("page-content").innerHTML = '<section class="panel empty">Loading live workspace data…</section>';
  try {
    const renderers = {
      overview: loadOverview,
      transactions: loadTransactions,
      alerts: loadAlerts,
      cases: loadCases,
      explain: loadExplainability,
      "agent-lab": loadAgentLab,
      assistant: loadAssistant,
      model: loadModel,
      reports: loadReports,
      settings: loadSettings,
    };
    byId("page-content").innerHTML = await renderers[page]();
    setStatus(true, "API connected");
    if (page === "overview") {
      const metrics = await api("/api/metrics");
      byId("nav-alert-count").textContent = metrics.open_alerts;
    }
  } catch (error) {
    setStatus(false, "Service unavailable");
    byId("page-content").innerHTML = `${pageHeading(pageInfo[page][0], "Could not load this view.", "")}<section class="panel"><strong>Unable to load live data</strong><p class="muted">${escapeHtml(error.message)}</p><button class="button secondary" data-action="retry">Retry</button></section>`;
  }
}

function navigate(page) {
  const url = `#${page}`;
  if (location.hash === url) renderPage(page);
  else location.hash = url;
}

function renderScoreResult(result) {
  const decision = result.prediction === "review";
  const contributions = result.explanation.feature_contributions;
  const max = Math.max(1e-12, ...contributions.map((item) => Math.abs(item.value)));
  return `<div class="result-card"><div class="result-top"><strong class="risk-number">${pct(result.fraud_probability)}</strong><span class="badge ${decision ? "review" : "clear"}">${decision ? "REVIEW SIGNAL" : "NOT FLAGGED"}</span><span class="muted">TX-${result.transaction_id} · threshold ${pct(result.decision_threshold)} · ${escapeHtml(result.model_version)}</span></div>
    <div class="fuzzy-result"><strong>Fuzzy triage: ${pct(result.fuzzy.score)}</strong><span class="badge ${result.fuzzy.decision === "review" ? "review" : "clear"}">${escapeHtml(result.fuzzy.decision)}</span><small>${escapeHtml(result.fuzzy.method)}. This heuristic is separate from the trained model and is not proof of fraud.</small></div>
    <p class="muted">${escapeHtml(result.disclaimer)} Contributions are model explanations, not causal findings.</p>
    ${assessmentMarkup(result.assessment)}
      ${agentWorkflowMarkup(result.agent_workflow)}
    <div class="contribution-list">${contributions.slice(0, 10).map((item) => `<div class="contribution"><span title="${escapeHtml(item.feature)}">${escapeHtml(item.label || item.feature)}</span><span class="contribution-track"><span class="contribution-fill ${item.value < 0 ? "negative" : ""}" style="display:block;width:${Math.max(1, Math.abs(item.value) / max * 100)}%"></span></span><span class="contribution-value">${Number(item.value).toFixed(4)}</span></div>`).join("")}</div>
    <p class="muted">${escapeHtml(result.explanation.method)} in ${escapeHtml(result.explanation.output_space)}. <button class="text-link" data-action="waterfall" data-id="${result.transaction_id}">Download waterfall →</button> · <button class="text-link" data-action="explain-transaction" data-id="${result.transaction_id}">Full explanation page →</button> · <button class="text-link" data-action="investigate-transaction" data-id="${result.transaction_id}">Ask investigator →</button> · <button class="text-link" data-action="agent-lab-transaction" data-id="${result.transaction_id}">Open Agent Lab →</button></p>
  </div>`;
}

document.addEventListener("click", async (event) => {
  const viewChoice = event.target.closest("[data-view-choice]");
  if (viewChoice) {
    const mode = viewChoice.dataset.viewChoice;
    localStorage.setItem(VIEW_MODE_KEY, mode);
    applyViewMode(mode);
    byId("view-picker").close();
    return;
  }
  const nav = event.target.closest("[data-page]");
  if (nav) {
    navigate(nav.dataset.page);
    return;
  }
  const control = event.target.closest("[data-action]");
  if (!control) return;
  const action = control.dataset.action;
  try {
    if (action === "retry") await renderPage();
    if (action === "choose-view") {
      byId("view-picker").showModal();
      return;
    }
    if (action === "clear-chat") {
      state.assistantMessages = [];
      sessionStorage.removeItem("sentinelAssistantMessages");
      await renderPage("assistant");
      showToast("Investigation conversation cleared.");
      return;
    }
    if (action === "investigate-transaction") {
      navigate(`assistant?transaction=${encodeURIComponent(control.dataset.id)}`);
      return;
    }
    if (action === "agent-lab-transaction") {
      state.agentDemoResult = await api(`/api/transactions/${encodeURIComponent(control.dataset.id)}`);
      navigate("agent-lab");
      return;
    }
    if (action === "run-agent-demo") {
      control.disabled = true;
      try {
        const demo = await api("/api/demo/review-cases", {
          method: "POST",
          body: JSON.stringify({ count: 1 }),
        });
        const transactionId = demo.transactions[0].transaction_id;
        state.agentDemoResult = await api(`/api/transactions/${transactionId}`);
        showToast(`Agent walkthrough ready for TX-${transactionId}.`);
        navigate("agent-lab");
      } finally {
        control.disabled = false;
      }
      return;
    }
    if (action === "start-simulator") {
      const interval = Number(byId("simulator-interval")?.value || 3);
      await api("/api/simulator/start", {
        method: "POST",
        body: JSON.stringify({ interval_seconds: interval }),
      });
      showToast("Synthetic demo transaction feed started.");
      await renderPage("overview");
      return;
    }
    if (action === "stop-simulator") {
      await api("/api/simulator/stop", { method: "POST" });
      showToast("Synthetic demo transaction feed stopped.");
      await renderPage("overview");
      return;
    }
    if (action === "generate-demo-reviews") {
      const result = await api("/api/demo/review-cases", {
        method: "POST",
        body: JSON.stringify({ count: 5 }),
      });
      showToast(result.message);
      if (state.page === "alerts") state.alertFilter = "open";
      await renderPage();
      return;
    }
    if (action === "configure-key") {
      const dialog = byId("key-dialog");
      $("#key-form [name=api_key]").value = "";
      dialog.showModal();
      $("#key-form [name=api_key]").focus();
      return;
    }
    if (action === "close-key-dialog") {
      byId("key-dialog").close();
      return;
    }
    if (action === "toggle-menu") {
      const sidebar = $(".sidebar");
      const open = sidebar.classList.toggle("mobile-open");
      control.setAttribute("aria-expanded", String(open));
      return;
    }
    if (action === "new-score") {
      navigate("transactions");
      setTimeout(() => {
        const panel = byId("score-panel");
        if (panel) {
          panel.open = true;
          panel.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      }, 100);
    }
    if (action === "transaction") navigate(`explain?transaction=${control.dataset.id}`);
    if (action === "explain-transaction") navigate(`explain?transaction=${control.dataset.id}`);
    if (action === "transaction-page") {
      state.transactionOffset = Number(control.dataset.offset);
      await renderPage("transactions");
    }
    if (action === "clear-transaction-filters") {
      state.transactionSearch = "";
      state.transactionDecision = "";
      state.transactionOffset = 0;
      await renderPage("transactions");
    }
    if (action === "open-case") {
      const result = await api(`/api/cases/${control.dataset.alert}`, { method: "POST" });
      state.selectedCase = result.id;
      navigate("cases");
      showToast(`Investigation case #${result.id} opened.`);
    }
    if (action === "select-case") {
      state.selectedCase = Number(control.dataset.id);
      await renderPage("cases");
    }
    if (action === "clear-key") {
      sessionStorage.removeItem("fraudApiKey");
      showToast("Session API key cleared.");
      await renderPage("settings");
    }
    if (action === "download-report") {
      const response = await fetch(`/api/reports/file/${encodeURIComponent(control.dataset.filename)}`, {
        headers: sessionStorage.getItem("fraudApiKey")
          ? { "X-API-Key": sessionStorage.getItem("fraudApiKey") }
          : {},
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || `Download failed (${response.status})`);
      }
      const blobUrl = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = control.dataset.filename;
      link.click();
      URL.revokeObjectURL(blobUrl);
    }
    if (action === "waterfall") {
      const response = await fetch(`/api/explanations/${control.dataset.id}/waterfall`, {
        headers: sessionStorage.getItem("fraudApiKey")
          ? { "X-API-Key": sessionStorage.getItem("fraudApiKey") }
          : {},
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || `Waterfall request failed (${response.status})`);
      }
      const blobUrl = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = `waterfall-${control.dataset.id}.png`;
      link.click();
      URL.revokeObjectURL(blobUrl);
    }
  } catch (error) {
    showToast(error.message, true);
  }
});

document.addEventListener("submit", async (event) => {
  const form = event.target;
  event.preventDefault();
  try {
    if (form.id === "transaction-filter") {
      const data = new FormData(form);
      state.transactionSearch = String(data.get("search") || "").trim();
      state.transactionDecision = String(data.get("decision") || "");
      state.transactionOffset = 0;
      await renderPage("transactions");
    } else if (form.id === "score-form") {
      const data = new FormData(form);
      const payload = Object.fromEntries(data.entries());
      for (const key of ["step"]) payload[key] = Number(payload[key]);
      for (const key of ["amount", "oldbalanceOrg", "oldbalanceDest"]) payload[key] = Number(payload[key]);
      const button = form.querySelector("button[type=submit]");
      button.disabled = true;
      $("#score-message").textContent = "Scoring with the active model…";
      const result = await api("/api/predict", { method: "POST", body: JSON.stringify(payload) });
      byId("score-result").innerHTML = renderScoreResult(result);
      $("#score-message").textContent = "Assessment complete.";
      showToast(`Transaction TX-${result.transaction_id} scored.`);
    } else if (form.id === "explanation-form") {
      const id = new FormData(form).get("transaction_id");
      navigate(`explain?transaction=${encodeURIComponent(id)}`);
    } else if (form.id === "case-note-form") {
      const note = new FormData(form).get("note");
      await api(`/api/cases/${state.selectedCase}/notes`, { method: "POST", body: JSON.stringify({ note }) });
      showToast("Case note added.");
      await renderPage("cases");
    } else if (form.id === "resolve-case-form") {
      const resolution = new FormData(form).get("resolution");
      await api(`/api/cases/${state.selectedCase}/resolve`, { method: "POST", body: JSON.stringify({ resolution }) });
      showToast("Case resolved.");
      await renderPage("cases");
    } else if (form.id === "document-form") {
      const document = Object.fromEntries(new FormData(form).entries());
      const saved = await api("/api/documents", { method: "POST", body: JSON.stringify(document) });
      form.reset();
      $("#document-message").textContent = `Source #${saved.id} saved locally.`;
      showToast("Evidence source added.");
    } else if (form.id === "investigate-form") {
      const data = new FormData(form);
      const question = String(data.get("question") || "").trim();
      const conversation = state.assistantMessages.slice(-8);
      state.assistantMessages = [...conversation, { role: "user", content: question }].slice(-8);
      sessionStorage.setItem("sentinelAssistantMessages", JSON.stringify(state.assistantMessages));
      const thread = byId("assistant-thread");
      thread.innerHTML = state.assistantMessages.map((message) => `<article class="chat-message ${message.role}"><strong>${message.role === "assistant" ? "Investigator assistant" : "You"}</strong><p>${escapeHtml(message.content)}</p></article>`).join("");
      const request = { question, conversation };
      const linkedTransactionId = data.get("transaction_id");
      if (linkedTransactionId) request.transaction_id = Number(linkedTransactionId);
      const output = byId("investigation-result");
      output.innerHTML = '<div class="evidence-card">Retrieving playbook evidence and transaction explanation…</div>';
      const result = await api("/api/investigate", { method: "POST", body: JSON.stringify(request) });
      state.assistantMessages = [...state.assistantMessages, { role: "assistant", content: result.answer }].slice(-8);
      sessionStorage.setItem("sentinelAssistantMessages", JSON.stringify(state.assistantMessages));
      thread.innerHTML = state.assistantMessages.map((message) => `<article class="chat-message ${message.role}"><strong>${message.role === "assistant" ? "Investigator assistant" : "You"}</strong><p>${escapeHtml(message.content)}</p></article>`).join("");
      const prediction = result.prediction;
      output.innerHTML = `<div class="evidence-card"><strong>Response mode</strong><br>${result.llm_used ? "Local Ollama generation grounded in retrieved sources · human verification required" : "Deterministic transaction explanation + local cited evidence retrieval; enable Ollama for generated conversation"}${result.llm_error ? `<br>${escapeHtml(result.llm_error)}` : ""}</div>${prediction ? `<div class="evidence-card"><strong>Transaction assessment · triage only</strong><br>TX-${escapeHtml(prediction.id)}<p>${escapeHtml(prediction.explanation.interpretation_note || "Contributions describe model output, not cause or intent.")}</p>${assessmentMarkup(prediction.assessment)}<h3>All model feature contributions</h3>${featureBars(prediction.explanation.feature_contributions, 12)}<p>Fuzzy triage: ${pct(prediction.fuzzy.score)} · ${escapeHtml(prediction.fuzzy.decision)}; a separate heuristic, not another probability.</p></div>` : ""}${result.evidence.map((item) => `<div class="evidence-card"><small>[Source ${item.document_id}] ${escapeHtml(item.source)} · relevance ${Number(item.relevance).toFixed(3)}</small>${escapeHtml(item.text)}</div>`).join("") || '<p class="muted">No relevant documents were found. Add approved documents above; this is not evidence of fraud.</p>'}`;
      if (prediction?.agent_workflow) {
        output.insertAdjacentHTML("beforeend", agentWorkflowMarkup(prediction.agent_workflow));
      }
      form.reset();
      if (linkedTransactionId) form.elements.transaction_id.value = linkedTransactionId;
      showToast("Grounded investigation response received.");
    } else if (form.id === "settings-key-form") {
      const key = String(new FormData(form).get("api_key") || "").trim();
      if (key) sessionStorage.setItem("fraudApiKey", key);
      else sessionStorage.removeItem("fraudApiKey");
      showToast(key ? "API key saved for this browser session." : "No API key entered.");
      await renderPage("settings");
    } else if (form.id === "key-form") {
      const key = String(new FormData(form).get("api_key") || "").trim();
      if (key) sessionStorage.setItem("fraudApiKey", key);
      else sessionStorage.removeItem("fraudApiKey");
      byId("key-dialog").close();
      showToast(key ? "API key saved for this browser session." : "Session API key cleared.");
      await renderPage();
    }
  } catch (error) {
    showToast(error.message, true);
    const message = $("#score-message");
    if (form.id === "score-form" && message) message.textContent = error.message;
    const documentMessage = $("#document-message");
    if (form.id === "document-form" && documentMessage) documentMessage.textContent = error.message;
    const output = byId("investigation-result");
    if (form.id === "investigate-form" && output) output.innerHTML = `<div class="evidence-card">${escapeHtml(error.message)}</div>`;
  } finally {
    const button = form.querySelector("button[type=submit]");
    if (button) button.disabled = false;
  }
});

document.addEventListener("change", async (event) => {
  if (event.target.id === "alert-filter") {
    state.alertFilter = event.target.value;
    await renderPage("alerts");
  }
});

byId("refresh").addEventListener("click", () => renderPage());
window.setInterval(() => {
  const activePage = location.hash.slice(1).split("?")[0] || "overview";
  if (
    document.visibilityState === "visible"
    && ["overview", "transactions", "alerts"].includes(activePage)
    && !state.liveRefreshInProgress
  ) {
    state.liveRefreshInProgress = true;
    renderPage(activePage).finally(() => {
      state.liveRefreshInProgress = false;
    });
  }
}, 2500);
byId("dismiss-banner").addEventListener("click", () => {
  document.querySelector(".research-banner").classList.add("hidden");
});
window.addEventListener("hashchange", () => {
  const [page, query = ""] = location.hash.slice(1).split("?");
  state.page = page || "overview";
  renderPage(state.page);
});

state.assistantMessages = loadAssistantMessages();
const initialPage = location.hash.slice(1).split("?")[0] || "overview";
const savedViewMode = localStorage.getItem(VIEW_MODE_KEY);
if (savedViewMode === "desktop" || savedViewMode === "mobile" || savedViewMode === "auto") {
  applyViewMode(savedViewMode);
} else {
  applyViewMode("auto");
}
if (sessionStorage.getItem("researchBannerDismissed") === "true") {
  document.querySelector(".research-banner").classList.add("hidden");
}
byId("dismiss-banner").addEventListener("click", () => sessionStorage.setItem("researchBannerDismissed", "true"));
renderPage(initialPage);
if (savedViewMode === null) byId("view-picker").showModal();
if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1")) {
  navigator.serviceWorker.register("/service-worker.js").catch((error) => {
    console.error("Could not register the offline app shell:", error);
  });
}
