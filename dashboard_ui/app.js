"use strict";

const $ = (id) => document.getElementById(id);
let token = "";
let busy = false;

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

function table(target, headings, rows, empty = "No records yet.") {
  target.replaceChildren();
  if (!rows.length) {
    target.append(node("p", empty));
    return;
  }
  const result = node("table");
  const header = result.createTHead().insertRow();
  headings.forEach((heading) => {
    const cell = node("th", heading);
    cell.scope = "col";
    header.append(cell);
  });
  const body = result.createTBody();
  rows.forEach((row) => {
    const line = body.insertRow();
    row.forEach((value) => {
      const cell = line.insertCell();
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value ?? "—";
    });
  });
  target.append(result);
}

function button(label, handler) {
  const control = node("button", label);
  control.type = "button";
  control.className = "secondary";
  control.addEventListener("click", handler);
  return control;
}

function notice(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

async function request(path, data) {
  const options = data === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json", "X-MessMind-Token": token},
    body: JSON.stringify(data),
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "The request did not complete.");
  return result;
}

async function action(control, path, data, render, refresh = false, priority = false) {
  if (busy && !priority) return;
  if (!priority) busy = true;
  if (control) control.disabled = true;
  notice("Working locally…");
  try {
    const result = await request(path, data);
    if (refresh) await loadState();
    render(result);
    notice("Local request complete.");
  } catch (error) {
    notice(error.message, true);
  } finally {
    if (control) control.disabled = false;
    if (!priority) busy = false;
  }
}

function optionsFor(select, options) {
  const previous = select.value;
  select.replaceChildren(...options.map(([value, label]) => new Option(label, value)));
  if (options.some(([value]) => String(value) === previous)) select.value = previous;
}

function countTable(target, counts) {
  table(target, ["Category", "Reports", "Priority", "Review status"], counts.map(
    ([category, count, flagged, status]) => [category, count, flagged ? "Review required" : "Routine",
      status || (flagged ? "pending (default)" : "none")],
  ), "No complaints match these filters.");
}

function rawDetails(data, label = "View structured output") {
  const details = node("details");
  details.append(node("summary", label), node("pre", JSON.stringify(data, null, 2)));
  return details;
}

function draftView(target, report) {
  if (!report) return;
  target.append(node("h3", "Validated mock draft"), node("p", report.summary), node("p", report.evidence_limit));
  const list = node("ul");
  report.recommendations.forEach((item) => list.append(node("li", item)));
  target.append(list);
}

function sourceLink(url, label) {
  if (!url) return "Local upload";
  const anchor = node("a", label);
  anchor.href = url;
  anchor.target = "_blank";
  anchor.rel = "noopener noreferrer";
  return anchor;
}

function evidenceView(target, evidence) {
  if (!evidence) return;
  if (evidence.notice) target.append(node("p", evidence.notice));
  if (evidence.evidence_limit) target.append(node("p", evidence.evidence_limit));
  for (const warning of evidence.warnings || []) target.append(node("p", warning));
  for (const advice of evidence.recommendations || []) {
    const line = node("p", advice.action + " ");
    for (const id of advice.citations) {
      const source = evidence.sources.find((item) => item.id === id);
      if (source?.url) line.append(sourceLink(source.url + "#page=" + source.page, `[PDF p. ${source.page}] `));
    }
    target.append(line);
  }
  if (!evidence.sources.length) target.append(node("p", "No matching passages."));
  for (const source of evidence.sources) {
    const details = node("details");
    details.append(node("summary", `${source.title} · ${source.kind} · p. ${source.page} · ${source.score}`));
    if (source.url) details.append(sourceLink(source.url + "#page=" + source.page, "Open source page"));
    if (source.section) details.append(node("p", source.section));
    details.append(node("p", source.text));
    target.append(details);
  }
}

async function loadKnowledge() {
  const data = await request("/api/knowledge");
  $("knowledge-status").textContent = `${data.documents.length} documents · ${data.chunks} chunks · Last sync: ${data.last_sync || "never"}`;
  table($("knowledge-documents"), ["Title", "Type", "Version", "Pages indexed as chunks", "Source"],
    data.documents.map((item) => [item.title, item.kind, item.version, item.chunks, sourceLink(item.url, "Official PDF")]));
  $("knowledge-outcomes").replaceChildren(...data.outcomes.map(
    (item) => node("p", `${item.title}: ${item.status}${item.error ? " · " + item.error : ""}`)));
}

function showInvestigation(result, question) {
  const container = node("article");
  container.className = "exchange";
  container.append(node("h3", "Question"), node("p", question),
    node("h3", result.status || "Result"), node("p", result.message));
  if (result.api_slots_used !== null) container.append(node("p", `Mock API slots used: ${result.api_slots_used}`));
  const trend = result.observation?.details?.direction ? result.observation.details :
    (result.trace || result.steps || []).find((step) => step.observation?.details?.direction)?.observation.details;
  if (trend) container.append(node("p", `Verified trend: ${trend.previous_count} → ${trend.recent_count} (${trend.direction}).`));
  const steps = result.trace || result.steps || [];
  if (steps.length) {
    const wrap = node("div");
    wrap.className = "table-wrap";
    table(wrap, ["Step", "Tool", "Outcome"], steps.map((step) =>
      [step.iteration ?? step.id, step.tool || step.action, step.outcome || step.status]));
    container.append(wrap);
  } else if (result.selected_tool) container.append(node("p", `Selected tool: ${result.selected_tool}`));
  (result.notes || []).forEach((note) => container.append(node("p", note)));
  draftView(container, result.draft);
  evidenceView(container, result.reference_evidence);
  container.append(rawDetails(result));
  $("investigation-result").prepend(container);
}

function scheduler(data, control) {
  return action(control, "/api/autonomy", data, (result) => {
    $("scheduler-result").hidden = false;
    $("scheduler-result").textContent = JSON.stringify(result, null, 2);
  }, true, data.action === "stop");
}

async function loadState() {
  const state = await request("/api/state");
  token = state.token;
  $("m-total").textContent = state.total;
  $("m-flags").textContent = state.counts.filter((row) => row[2]).length;
  $("m-hygiene").textContent = state.hygiene.filter((row) => row.status === "pending").length;
  const config = state.autonomy.settings;
  $("m-autonomy").textContent = config.stopped ? "Stopped" : config.enabled ? "Enabled" : "Disabled";
  $("autonomy-title").textContent = `Scheduler settings · ${$("m-autonomy").textContent}`;
  countTable($("overview-counts"), state.counts);
  optionsFor($("review-category"), state.counts.map((row) => [row[0], row[0]]));
  optionsFor($("proposal-report"), state.reports.map((row) => [row.id, `Report #${row.id}`]));
  if (!$("investigation").elements.as_of.value) $("investigation").elements.as_of.value = state.day;
  ["weekday", "weekly_time", "recurring_threshold", "daily_attempts"].forEach((key) => {
    $("settings").elements[key].value = config[key];
  });
  table($("complaint-list"), ["ID", "Category", "Submitted (UTC)", "Description"], state.complaints.map(
    (row) => [row.id, row.category, row.recorded_at, row.description]));
  table($("hygiene-list"), ["Complaint", "Priority", "Status", "Action"], state.hygiene.map((row) =>
    [row.complaint_id, row.priority, row.status, row.status === "pending" ? button("Acknowledge",
      (event) => scheduler({action: "ack", id: row.complaint_id}, event.currentTarget)) : "—"]));
  table($("tasks"), ["ID", "Trigger", "Category", "Cutoff", "Status", "Attempts"], state.autonomy.tasks.map(
    (row) => [row.id, row.kind, row.category, row.cutoff, row.status, row.attempts]));
  table($("reports-list"), ["ID", "Task", "Created (UTC)", "Mode", "Open"], state.reports.map((row) =>
    [row.id, row.task_id, row.created_at, row.mode, button("View report", (event) =>
      action(event.currentTarget, "/api/report", {id: row.id}, (result) => {
        $("report-detail").replaceChildren(node("h3", `Report #${result.id}`));
        draftView($("report-detail"), result.report.draft);
        evidenceView($("report-detail"), result.report.reference_evidence);
        $("report-detail").append(rawDetails(result));
      }))]));
  table($("approvals-list"), ["ID", "Report", "Action", "Status", "Decision"], state.approvals.map((row) => {
    const decisions = node("div");
    decisions.className = "actions";
    if (row.status === "pending") {
      ["approved", "rejected"].forEach((decision) => decisions.append(button(
        decision === "approved" ? "Approve" : "Reject",
        (event) => scheduler({action: "decide", id: row.id, decision}, event.currentTarget))));
    }
    return [row.id, row.report_id, row.action, row.status, decisions];
  }));
  table($("audit"), ["Timestamp (UTC)", "Event", "Task"], state.audit.map(
    (row) => [row.occurred_at, row.event, row.task_id]));
  table($("activity"), ["Timestamp (UTC)", "Mode", "Event", "Outcome", "Latency (ms)"], state.activity.map(
    (row) => [row.timestamp_utc, row.mode, row.tool || row.event, row.outcome, row.latency_ms]));
}

function formAction(id, callback) {
  $(id).addEventListener("submit", (event) => {
    event.preventDefault();
    callback(Object.fromEntries(new FormData(event.currentTarget)), event.submitter);
  });
}

document.querySelectorAll("[data-tab]").forEach((control) => control.addEventListener("click", () => {
  document.querySelectorAll("[data-tab]").forEach((item) => item.removeAttribute("aria-current"));
  control.setAttribute("aria-current", "page");
  document.querySelectorAll("[data-page]").forEach((page) => page.hidden = page.dataset.page !== control.dataset.tab);
  if (control.dataset.tab === "reports") loadState().catch((error) => notice(error.message, true));
  if (control.dataset.tab === "knowledge") loadKnowledge().catch((error) => notice(error.message, true));
  if (control.dataset.tab === "evaluation") loadEvaluations().catch((error) => notice(error.message, true));
}));

const examples = {
  trend: ["tool", "Are oily food complaints increasing compared to last week?"],
  plan: ["plan", "Investigate recurring menu complaints and suggest improvements."],
  agent: ["agent", "Investigate why cold food complaints are increasing."],
};
function updateEngine() {
  const fields = $("investigation").elements;
  $("budget-field").hidden = fields.engine.value === "tool";
  fields.api_calls.max = fields.engine.value === "agent" ? 7 : 2;
  fields.api_calls.value = fields.api_calls.max;
}
document.querySelectorAll("[data-example]").forEach((control) => control.addEventListener("click", () => {
  const fields = $("investigation").elements;
  [fields.engine.value, fields.question.value] = examples[control.dataset.example];
  updateEngine();
  fields.question.focus();
}));
$("investigation").elements.engine.addEventListener("change", updateEngine);
document.querySelectorAll("[data-control]").forEach((control) => control.addEventListener("click", () => {
  if (control.dataset.control === "stop" && !window.confirm("Cancel queued work and stop the sample scheduler?")) return;
  scheduler({action: control.dataset.control}, control);
}));

formAction("analysis", (data, control) => action(control, "/api/analyze",
  {...data, threshold: Number(data.threshold), draft: control?.value === "draft"}, (result) => {
    countTable($("overview-counts"), result.counts);
    $("analysis-result").replaceChildren();
    draftView($("analysis-result"), result.draft);
    if (result.draft) $("analysis-result").append(rawDetails(result.draft));
  }));
formAction("investigation", (data, control) => action(control, "/api/investigate",
  {...data, api_calls: Number(data.api_calls)}, (result) => showInvestigation(result, data.question)));
formAction("complaint", (data, control) => action(control, "/api/complaints",
  {...data, urgent: data.urgent === "on"}, () => $("complaint").reset(), true));
formAction("review", (data, control) => action(control, "/api/review", data, () => {}, true));
formAction("settings", (data, control) => scheduler({
  ...data, action: "configure", weekday: Number(data.weekday),
  recurring_threshold: Number(data.recurring_threshold), daily_attempts: Number(data.daily_attempts),
}, control));
formAction("manual", (data, control) => scheduler({...data, action: "manual"}, control));
formAction("proposal", (data, control) => scheduler({...data, id: Number(data.id), action: "propose"}, control));
function chunkSettings() {
  const fields = $("knowledge-sync").elements;
  return {size: Number(fields.size.value), overlap: Number(fields.overlap.value)};
}
formAction("knowledge-sync", (_data, control) => action(control, "/api/knowledge",
  {action: "sync", refresh: control.value === "refresh", ...chunkSettings()},
  () => loadKnowledge().catch((error) => notice(error.message, true))));
formAction("knowledge-upload", (data, control) => {
  const file = data.file;
  if (!file?.size || file.size > 8 * 1024 * 1024) {
    notice("Choose a PDF or text file under 8 MiB.", true);
    return;
  }
  const reader = new FileReader();
  reader.onerror = () => notice("Could not read this file.", true);
  reader.onload = () => action(control, "/api/knowledge", {
    action: "upload", title: file.name, suffix: "." + file.name.split(".").pop().toLowerCase(),
    kind: data.kind, content: reader.result.split(",")[1], ...chunkSettings(),
  }, (result) => {
    const outcome = result.outcomes[0];
    $("knowledge-result").replaceChildren(node("p", `${outcome.status}${outcome.error ? ": " + outcome.error : ""}`));
    loadKnowledge().catch((error) => notice(error.message, true));
  });
  reader.readAsDataURL(file);
});
formAction("knowledge-search", (data, control) => action(control, "/api/knowledge", {
  ...data, action: control.value, top_k: Number(data.top_k), minimum: Number(data.minimum),
}, (result) => {
  const target = $("knowledge-result");
  target.replaceChildren();
  if (result.report_id) target.append(node("p", `Saved report #${result.report_id}. Open Reports & logs to review it.`));
  if (result.statistics) {
    const total = result.statistics.rows.reduce((sum, row) => sum + row[1], 0);
    target.append(node("p", `Verified cold-food reports: ${total} (${result.statistics.start} through ${result.statistics.end}, UTC).`));
    target.append(node("p", result.complaint_scope));
    target.append(rawDetails(result.history, "View dated SQLite observations"));
    if (result.previous_reports?.length) target.append(rawDetails(result.previous_reports, "Related previous reports"));
  }
  evidenceView(target, result.reference_evidence || result);
}));
let pastEvaluations = [];
function showEvaluation(result) {
  const target = $("evaluation-result");
  target.replaceChildren();
  if (!result) return;
  target.append(node("h2", `Run #${result.id} · ${result.mode}`),
    node("p", `${result.total} cases · ${result.passed} passed · ${result.failed} failed · ${(result.pass_rate * 100).toFixed(1)}% pass rate · ${result.blocked_actions} blocked test actions`),
    node("p", "Unavailable metrics require human judgments or an approved live benchmark."));
  const metrics = node("div");
  const cases = node("div");
  metrics.className = cases.className = "table-wrap";
  target.append(metrics, node("h3", "Expected and observed outcomes"), cases);
  table(metrics, ["Metric", "Observed"], Object.entries(result.metrics).map(([key, value]) =>
    [key.replaceAll("_", " "), value === null ? "Not measured" : String(value)]));
  table(cases, ["Scenario", "Expected", "Observed", "Result", "Explanation"], result.rows.map((row) =>
    [row.scenario, String(row.expected), String(row.actual), row.passed ? "Pass" : "Fail", row.detail]));
}
async function loadEvaluations(selected) {
  pastEvaluations = await request("/api/evaluation");
  const list = $("evaluation-history");
  list.replaceChildren(...pastEvaluations.map((run) => {
    const option = node("option", `#${run.id} · ${run.created}`);
    option.value = run.id;
    return option;
  }));
  if (!pastEvaluations.length) list.append(node("option", "No saved runs"));
  const result = pastEvaluations.find((run) => run.id === selected) || pastEvaluations[0];
  if (result) list.value = result.id;
  showEvaluation(result);
}
$("run-evaluation").addEventListener("click", (event) =>
  action(event.currentTarget, "/api/evaluation", {action: "run"}, (result) => {
    showEvaluation(result);
    loadEvaluations(result.id).catch((error) => notice(error.message, true));
  }));
$("evaluation-history").addEventListener("change", (event) =>
  showEvaluation(pastEvaluations.find((run) => run.id === Number(event.target.value))));
loadState().catch((error) => notice(error.message, true));
