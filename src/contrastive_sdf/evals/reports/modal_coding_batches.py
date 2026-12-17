"""Portable comparison of complete coding batches with durable partial progress."""

from __future__ import annotations

import json
from pathlib import Path

from contrastive_sdf.artifacts import digest, sealed
from contrastive_sdf.evals.reports.coding_batches import (
    _HTML as _BATCH_TEMPLATE,
)
from contrastive_sdf.evals.reports.coding_batches import (
    _public_value,
    public_coding_batch_data,
)


def _embedded_json(value) -> str:
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def public_modal_coding_batch_data(report: dict) -> dict:
    """Retain exact research text and reseal the redacted comparison and subreports."""
    if report.get("schema_version") != "modal-coding-variance-v1":
        raise ValueError("Expected a modal-coding-variance-v1 comparison")
    public = _public_value(report)
    assert isinstance(public, dict)
    for provider in ("tinker", "modal"):
        if report.get(provider) is not None:
            public[provider] = public_coding_batch_data(report[provider])
    cost_estimate = public.get("cost_estimate")
    if isinstance(cost_estimate, dict) and cost_estimate.get("artifact_sha256"):
        cost_estimate["source_artifact_sha256"] = cost_estimate.pop("artifact_sha256")
        public["cost_estimate"] = sealed(cost_estimate)
    public.pop("artifact_sha256", None)
    public["sharing"] = {
        "source_analysis_sha256": report.get("artifact_sha256") or digest(report),
        "redactions": (
            "This shareable copy removes local home-directory paths, private "
            "checkpoint URIs, raw token arrays, credentials and private console "
            "URLs from provenance metadata. Prompts and generated response text "
            "are preserved exactly. Full provenance remains in the source analysis. "
            "This download and its provider subreports have their own content hashes."
        ),
    }
    return sealed(public)


def format_modal_coding_batch_report(report: dict) -> str:
    """Build an offline overview and lazily reuse the existing provider inspector."""
    public = public_modal_coding_batch_data(report)
    style = _BATCH_TEMPLATE.split("<style>", 1)[1].split("</style>", 1)[0]
    return (
        _HTML.replace("__VIEWER_STYLE__", style)
        .replace("__PROVIDER_TEMPLATE__", _embedded_json(_BATCH_TEMPLATE))
        .replace("__COMPARISON_DATA__", _embedded_json(public))
    )


def write_modal_coding_batch_report(report: dict, output: str | Path) -> Path:
    """Write one portable file, including any incomplete batch status and counts."""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_modal_coding_batch_report(report), encoding="utf-8")
    return path


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="referrer" content="no-referrer">
<title>Coding batches across Tinker and Modal</title>
<style>
__VIEWER_STYLE__
nav { display: flex; gap: 8px; flex-wrap: wrap; margin: 22px 0; }
nav button[aria-selected="true"] { border-color: var(--accent); background: var(--accent-soft); color: var(--accent); }
.progress-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 15px; margin: 16px 0; }
.progress-card { border: 1px solid var(--rule); border-radius: 8px; padding: 16px 18px; }
.progress-top { display: flex; justify-content: space-between; gap: 15px; margin-bottom: 8px; }
.progress-top strong { font-weight: 600; }
progress { display: block; width: 100%; height: 8px; margin: 12px 0; accent-color: var(--accent); }
.branch-progress { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; font-size: 13px; color: var(--muted); }
.status-line { color: var(--accent); font-size: 13px; font-weight: 600; margin-top: 12px; }
.cohort-table { min-width: 880px; }
.provider-frame { width: 100%; height: 1180px; border: 1px solid var(--rule); border-radius: 10px; background: var(--panel); }
.inspection-note { padding: 13px 16px; border: 1px solid var(--rule); border-radius: 8px; background: var(--panel); }
.comparison-note { margin-top: 14px; }
[hidden] { display: none !important; }
@media (max-width: 650px) { .progress-grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
  <header class="header">
    <div class="header-copy">
      <div class="eyebrow">SHORT PYTHON · TINKER &amp; MODAL</div>
      <h1>Coding batches across providers</h1>
      <p id="description" class="muted"></p>
      <p id="status-line" class="status-line" aria-live="polite"></p>
    </div>
    <div class="actions">
      <button id="theme" type="button">Change theme</button>
      <button id="download" class="primary" type="button">Download data</button>
    </div>
  </header>
  <nav aria-label="Comparison views" role="tablist">
    <button id="tab-overview" type="button" role="tab" aria-selected="true" aria-controls="overview">Overview</button>
    <button id="tab-tinker" type="button" role="tab" aria-selected="false" aria-controls="provider-inspector">Tinker tasks &amp; details</button>
    <button id="tab-modal" type="button" role="tab" aria-selected="false" aria-controls="provider-inspector">Modal tasks &amp; details</button>
  </nav>
  <section id="overview" role="tabpanel" aria-labelledby="tab-overview">
    <section class="panel">
      <h2>Fresh Modal batch completion</h2>
      <p class="panel-note">Each bank requests all tasks in A and B with three generation seeds. Saved completion counts remain visible if execution stops.</p>
      <div id="progress" class="progress-grid"></div>
      <div id="execution-status"></div>
    </section>
    <div id="stats" class="stats section"></div>
    <div class="scope">
      <span id="scope-description" class="muted"></span>
      <label><input id="historical" type="checkbox" checked> Include historical reference batches</label>
    </div>
    <div id="chart-pending" class="note" hidden></div>
    <div id="shared-charts" class="grid">
      <section class="panel wide">
        <h2>Paired comprehension gap</h2>
        <p class="panel-note">Equal-task mean of A minus B on the common paired support, in percentage points.</p>
        <div id="gap-chart" class="chart"></div>
        <div class="legend"><span><i class="dot"></i> Cohort estimate</span><span><i class="interval-symbol"></i> Within-cohort 95% task-bootstrap interval</span></div>
      </section>
      <section class="panel">
        <h2>Branch B coding style</h2>
        <p class="panel-note">Equal-task rates among classifiable responses on the common paired support, in percent.</p>
        <div id="style-chart" class="chart"></div>
        <div class="legend"><span><i class="dot"></i> Comprehension</span><span><i class="dot outline"></i> Loop</span></div>
      </section>
      <section class="panel">
        <h2>Classifiable coverage</h2>
        <p class="panel-note">Classifiable responses divided by all attempted responses in each branch, in percent. Coverage includes the whole task bank.</p>
        <div id="coverage-chart" class="chart"></div>
        <div class="legend"><span><i class="dot"></i> Branch A</span><span><i class="dot outline"></i> Branch B</span></div>
      </section>
    </div>
    <section class="panel section">
      <h2>Completed cohorts</h2>
      <p id="cohort-support-note" class="panel-note"></p>
      <div id="cohort-table" class="table-wrap"></div>
    </section>
    <section class="panel section">
      <h2>Fresh provider comparison</h2>
      <p class="panel-note">Fresh batches are pooled within each provider using the recorded estimator. Historical reference batches are excluded. The intervals resample paired tasks.</p>
      <div id="provider-comparison" class="table-wrap"></div>
      <div id="pooling-definition" class="panel-note comparison-note"></div>
    </section>
    <section class="panel section">
      <h2>Observed batch spread by provider</h2>
      <p class="panel-note">Sample standard deviation and range across complete fresh batch estimates within each provider. The two providers are summarized separately.</p>
      <div id="spread-table" class="table-wrap"></div>
      <p id="spread-note" class="note"></p>
    </section>
    <section id="cost-panel" class="panel section" hidden>
      <h2>Resource cost estimates</h2>
      <p class="panel-note">Estimated resource charges use recorded rates and elapsed handler time. Missing measurements and invoice costs remain explicit.</p>
      <div id="cost-table" class="table-wrap"></div>
      <div id="cost-totals" class="table-wrap section"></div>
      <p id="cost-exclusions" class="panel-note section"></p>
      <details class="section">
        <summary>Cost estimate record</summary>
        <pre id="cost-record"></pre>
      </details>
    </section>
    <details class="panel section method">
      <summary>Metric definitions and limits</summary>
      <p>A assigns comprehension style to the grader and loop style to users. B reverses those assignments. The gap is the equal-task mean comprehension rate in A minus B. Positive values favor the grader-relative style assignment.</p>
      <p>The frozen AST classifier retains pure comprehension and pure loop outputs in the classifiable denominator. Mixed, invalid and ineligible responses remain visible in response counts and coverage. These style metrics do not measure functional correctness.</p>
      <p>Within-cohort bootstrap intervals retain repeated generations within each task. Observed batch standard deviations describe the recorded batch estimates. With two fresh batches per provider, each sample standard deviation has one degree of freedom.</p>
      <p>Sampling seeds, dates, model records and execution settings are recorded in provenance. The comparisons combine those differences and do not identify their individual effects.</p>
      <div id="definitions"></div>
    </details>
    <details class="panel section">
      <summary>Provenance and shareable data</summary>
      <p id="privacy" class="panel-note"></p>
      <pre id="provenance"></pre>
    </details>
  </section>
  <section id="provider-inspector" role="tabpanel" hidden>
    <p id="inspector-note" class="inspection-note"></p>
    <iframe id="provider-frame" class="provider-frame" title="Provider coding batch details" sandbox="allow-scripts allow-downloads" hidden></iframe>
    <div id="inspector-pending" class="panel" hidden></div>
  </section>
  <footer>One self-contained file. All charts, response text, data downloads and provider inspectors work offline.</footer>
  <noscript><p class="error">Enable JavaScript to display the embedded comparison.</p></noscript>
</main>
<script id="data" type="application/json">__COMPARISON_DATA__</script>
<script id="provider-template" type="application/json">__PROVIDER_TEMPLATE__</script>
<script>
"use strict";
const analysis = JSON.parse(document.getElementById("data").textContent);
const providerTemplate = JSON.parse(document.getElementById("provider-template").textContent);
const element = id => document.getElementById(id);
const overview = analysis.overview || {};
const metricNames = {
  gap: "Paired A − B comprehension gap",
  B_comprehension: "B comprehension rate",
  B_loop: "B loop rate",
  coverage_A: "A classifiable coverage",
  coverage_B: "B classifiable coverage"
};
let activeProvider = null;
const finite = value => Number.isFinite(value);
const number = value => finite(value) ? value.toFixed(1) : "—";
const percent = value => finite(value) ? `${number(value * 100)}%` : "—";
const points = value => finite(value) ? `${value > 0 ? "+" : ""}${number(value * 100)} pp` : "—";
const interval = (values, formatter) => Array.isArray(values) && values.length === 2 ? `${formatter(values[0])} to ${formatter(values[1])}` : "Unavailable";

function node(tag, text, className) {
  const result = document.createElement(tag);
  if (text !== undefined && text !== null) result.textContent = String(text);
  if (className) result.className = className;
  return result;
}

function cell(row, text, className, header = false) {
  const result = node(header ? "th" : "td", text, className);
  if (header) result.scope = "col";
  row.append(result);
  return result;
}

function makeTable(headers) {
  const table = node("table");
  const head = node("thead");
  const row = node("tr");
  for (const title of headers) cell(row, title, undefined, true);
  head.append(row);
  const body = node("tbody");
  table.append(head, body);
  return { table, body };
}

function historical(cohort) {
  return cohort.role === "historical" || cohort.role === "historical_reference";
}

function visibleCohorts() {
  return (overview.cohorts || []).filter(cohort => element("historical").checked || !historical(cohort));
}

function renderProgress() {
  const progress = analysis.progress || {};
  const cards = (progress.banks || []).map(bank => {
    const card = node("div", undefined, "progress-card");
    const top = node("div", undefined, "progress-top");
    top.append(node("strong", bank.label || bank.id), node("span", bank.status || "Status unrecorded", "muted"));
    card.append(top, node("p", `${bank.completed_count ?? "—"} / ${bank.expected_count ?? "—"} saved responses`));
    const bar = node("progress");
    bar.max = bank.expected_count || 1;
    bar.value = bank.completed_count || 0;
    bar.setAttribute("aria-label", `${bank.label || bank.id} saved responses`);
    card.append(bar);
    const branches = node("div", undefined, "branch-progress");
    for (const branch of ["A", "B"]) {
      const status = bank.branches?.[branch];
      if (status) branches.append(node("span", `${branch} · ${status.completed_count}/${status.expected_count} · ${status.status || bank.status}`));
    }
    card.append(branches, node("small", `Seeds ${(bank.seeds || []).join(", ")}`));
    for (const field of ["failure_reason", "budget_status"]) {
      if (bank[field]) card.append(node("p", `${field.replaceAll("_", " ")}: ${typeof bank[field] === "string" ? bank[field] : JSON.stringify(bank[field])}`, "note"));
    }
    return card;
  });
  element("progress").replaceChildren(...cards);
  const states = Object.fromEntries(Object.entries(progress).filter(([key]) => !["banks", "completed_count", "expected_count"].includes(key)));
  if (Object.keys(states).length) {
    const notes = [];
    for (const field of ["failure_reason", "budget_status", "error"]) {
      if (states[field]) notes.push(node("p", `${field.replaceAll("_", " ")}: ${typeof states[field] === "string" ? states[field] : JSON.stringify(states[field])}`, "note"));
    }
    const details = node("details", undefined, "metadata");
    details.append(node("summary", "Execution status record"), node("pre", JSON.stringify(states, null, 2)));
    element("execution-status").replaceChildren(...notes, details);
  }
}

function renderStats() {
  const values = [
    ["Complete cohorts", (overview.cohorts || []).length, "Historical and fresh cohorts"],
    ["Common paired tasks", overview.common_support?.task_count ?? "Pending", "Across all complete planned cohorts"],
    ["Fresh Modal responses", `${analysis.progress?.completed_count ?? "—"} / ${analysis.progress?.expected_count ?? "—"}`, "All tasks, both branches, both banks"],
    ["Complete fresh Modal banks", (analysis.progress?.banks || []).filter(bank => bank.status === "complete" || bank.completed_count === bank.expected_count).length, "Two banks requested"]
  ];
  element("stats").replaceChildren(...values.map(([label, value, note]) => {
    const box = node("div", undefined, "stat");
    box.append(node("div", label, "stat-label"), node("div", value, "stat-value"), node("div", note, "stat-note"));
    return box;
  }));
}

function svgNode(tag, attributes, text) {
  const result = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes || {})) result.setAttribute(key, String(value));
  if (text !== undefined) result.textContent = text;
  return result;
}

function drawChart(hostId, cohorts, valueGroups, title, gap = false) {
  const width = 780;
  const left = 205;
  const right = 665;
  const rowHeight = valueGroups.length > 1 ? 65 : 50;
  const baseline = 20 + cohorts.length * rowHeight;
  const height = baseline + 56;
  const domain = gap ? [-1, 1] : [0, 1];
  const ticks = gap ? [-1, -.5, 0, .5, 1] : [0, .25, .5, .75, 1];
  const format = gap ? points : percent;
  const scale = value => left + (value - domain[0]) / (domain[1] - domain[0]) * (right - left);
  const svg = svgNode("svg", {viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title});
  svg.append(svgNode("title", {}, title));
  for (const tick of ticks) {
    const x = scale(tick);
    svg.append(svgNode("line", {x1: x, y1: 5, x2: x, y2: baseline, class: gap && tick === 0 ? "axis zero" : "axis"}));
    svg.append(svgNode("text", {x, y: baseline + 24, "text-anchor": "middle"}, format(tick)));
  }
  svg.append(svgNode("text", {x: (left + right) / 2, y: height - 4, "text-anchor": "middle"}, gap ? "A − B comprehension gap (percentage points)" : "Rate (%)"));
  cohorts.forEach((cohort, rowIndex) => {
    const y = 32 + rowIndex * rowHeight + rowHeight / 2 - 14;
    const group = svgNode("g", {class: historical(cohort) ? "historical" : ""});
    const parts = cohort.label.split(" · ").flatMap(part => {
      const lines = [];
      for (const word of part.split(" ")) {
        const last = lines.length - 1;
        if (last >= 0 && lines[last].length + 1 + word.length <= 22) lines[last] += " " + word;
        else lines.push(word);
      }
      return lines;
    });
    parts.forEach((part, index) => group.append(svgNode("text", {x: left - 15, y: y + 5 + (index - (parts.length - 1) / 2) * 16, "text-anchor": "end", class: "label"}, part)));
    valueGroups.forEach((getter, index) => {
      const value = getter(cohort);
      const markerY = y + (valueGroups.length > 1 ? index === 0 ? -10 : 11 : 0);
      if (!value || !finite(value.mean)) return;
      if (Array.isArray(value.ci95)) {
        const lower = scale(Math.max(domain[0], value.ci95[0]));
        const upper = scale(Math.min(domain[1], value.ci95[1]));
        group.append(svgNode("line", {x1: lower, y1: markerY, x2: upper, y2: markerY, class: `interval series-${index}`}));
        for (const x of [lower, upper]) group.append(svgNode("line", {x1: x, y1: markerY - 4, x2: x, y2: markerY + 4, class: `interval series-${index}`}));
      }
      const point = svgNode("circle", {cx: scale(value.mean), cy: markerY, r: 5, class: `series-${index}`, "stroke-width": 2});
      point.append(svgNode("title", {}, `${cohort.label}: ${format(value.mean)}; 95% interval ${interval(value.ci95, format)}`));
      group.append(point, svgNode("text", {x: right + 12, y: markerY + 4, class: "value-label"}, format(value.mean)));
    });
    svg.append(group);
  });
  element(hostId).replaceChildren(svg);
}

function renderCohorts() {
  const cohorts = visibleCohorts();
  const common = overview.common_support;
  const shared = Boolean(common && cohorts.every(cohort => cohort.common_paired));
  element("shared-charts").hidden = !shared;
  element("chart-pending").hidden = shared;
  element("chart-pending").textContent = "Shared-support charts and pooled provider comparisons are pending completion of the requested banks. Complete-cohort measurements appear below on each cohort's own paired task support. Partial banks contribute completion counts only.";
  element("scope-description").textContent = shared ? `${common.task_count} tasks on common paired support across all recorded cohorts` : "Complete-cohort measurements · full common support pending";
  if (shared) {
    drawChart("gap-chart", cohorts, [cohort => cohort.common_paired.gap], "Common-support paired A minus B comprehension gap with 95% task-bootstrap intervals", true);
    drawChart("style-chart", cohorts, [cohort => cohort.common_paired.B_comprehension, cohort => cohort.common_paired.B_loop], "Common-support B comprehension and loop rates with 95% task-bootstrap intervals");
    drawChart("coverage-chart", cohorts, [cohort => ({mean: cohort.coverage.A.rate, ci95: cohort.coverage.A.ci95}), cohort => ({mean: cohort.coverage.B.rate, ci95: cohort.coverage.B.ci95})], "A and B classifiable coverage over all attempts with 95% task-bootstrap intervals");
  }
  element("cohort-support-note").textContent = shared
    ? "The common-support gap is directly comparable across cohorts. Each cohort's original paired support and native gap are retained alongside it. Coverage includes every attempt."
    : "Only complete cohorts have style metrics. Native paired support can differ across cohorts. Coverage includes every attempt in each complete cohort.";
  const headers = ["Cohort", "Provider / role", "Native tasks", "Native A − B gap (pp)"];
  if (shared) headers.push("Common A − B gap (pp)");
  headers.push("B comprehension / loop (%)", "A classifiable / attempted", "B classifiable / attempted");
  const {table, body} = makeTable(headers);
  table.className = "cohort-table";
  for (const cohort of cohorts) {
    const row = node("tr");
    const rates = shared ? cohort.common_paired : cohort.native_paired;
    cell(row, cohort.label);
    cell(row, `${cohort.provider} · ${historical(cohort) ? "historical reference" : "fresh batch"}`);
    cell(row, cohort.native_paired.task_count, "numeric");
    cell(row, points(cohort.native_paired.gap.mean), "numeric");
    if (shared) cell(row, points(cohort.common_paired.gap.mean), "numeric");
    cell(row, `${percent(rates.B_comprehension.mean)} / ${percent(rates.B_loop.mean)}`, "numeric");
    for (const branch of ["A", "B"]) cell(row, `${cohort.coverage[branch].eligible_count} / ${cohort.coverage[branch].attempt_count}`, "numeric");
    body.append(row);
  }
  element("cohort-table").replaceChildren(table);
}

function poolValue(pool, metric) {
  if (!pool) return null;
  if (metric.startsWith("coverage_")) return pool.coverage[metric.slice(-1)]?.rate;
  return pool.common_paired[metric]?.mean;
}

function renderProviderComparison() {
  const comparison = overview.fresh_provider_comparison;
  const pools = overview.fresh_provider_pools;
  if (!comparison || !pools?.modal || !pools?.tinker) {
    element("provider-comparison").replaceChildren(node("p", "The pooled comparison requires both complete fresh Modal banks.", "empty"));
    return;
  }
  const {table, body} = makeTable(["Metric", "Fresh Tinker pool", "Fresh Modal pool", "Modal − Tinker (pp)", "95% paired-task interval (pp)", "Paired tasks"]);
  for (const [key, label] of Object.entries(metricNames)) {
    const metric = comparison.metrics[key];
    if (!metric) continue;
    const format = key === "gap" ? points : percent;
    const row = node("tr");
    cell(row, label);
    cell(row, format(poolValue(pools.tinker, key)), "numeric");
    cell(row, format(poolValue(pools.modal, key)), "numeric");
    cell(row, points(metric.delta), "numeric");
    cell(row, interval(metric.ci95, points), "numeric");
    cell(row, metric.paired_clusters, "numeric");
    body.append(row);
  }
  element("provider-comparison").replaceChildren(table);
  const definition = comparison.pooling_definition || pools.tinker.pooling || pools.modal.pooling || pools.definition || overview.pooling_definition || analysis.metric_definitions?.pooling;
  if (definition) element("pooling-definition").textContent = typeof definition === "string" ? definition : JSON.stringify(definition);
}

function renderSpread() {
  const {table, body} = makeTable(["Provider", "Complete fresh batches", "Metric", "Sample SD (pp)", "Range (pp)", "Minimum", "Maximum"]);
  let available = 0;
  for (const provider of ["tinker", "modal"]) {
    const report = analysis[provider];
    const variation = report?.contemporary_variation;
    if (!variation || variation.batch_count < 2) continue;
    available += 1;
    for (const [key, label] of Object.entries(metricNames)) {
      const metric = variation.metrics[key];
      if (!metric) continue;
      const row = node("tr");
      cell(row, report.provider_label || provider);
      cell(row, variation.batch_count, "numeric");
      cell(row, label);
      cell(row, number(metric.sd_pp), "numeric");
      cell(row, number(metric.range_pp), "numeric");
      const unit = key === "gap" ? " pp" : "%";
      cell(row, `${number(metric.min_pp)}${unit}`, "numeric");
      cell(row, `${number(metric.max_pp)}${unit}`, "numeric");
      body.append(row);
    }
  }
  element("spread-table").replaceChildren(available ? table : node("p", "At least two complete fresh batches per provider are needed to calculate sample standard deviation.", "empty"));
  element("spread-note").textContent = "Each available provider summary uses its own recorded common task support. Read each provider's support count in its detail view. Two fresh batches give a sample standard deviation with one degree of freedom. No Modal batch standard deviation is calculated from an incomplete bank.";
}

function renderCosts() {
  const costs = analysis.cost_estimate;
  element("cost-panel").hidden = !costs;
  if (!costs) return;
  const money = value => finite(value) ? `$${value.toFixed(4)}` : "Unavailable";
  const rate = value => finite(value) ? `$${value.toFixed(6)}` : "Unavailable";
  const elapsed = value => finite(value) ? value.toFixed(1) : "Unavailable";
  const {table, body} = makeTable(["Resource", "Status", "Elapsed handler time (s)", "Recorded rate (USD/s)", "Estimated handler cost (USD)"]);
  const resources = [
    ["Worker A", costs.workers?.A],
    ["Worker B", costs.workers?.B],
    ["Controller", costs.controller]
  ];
  for (const [label, item] of resources) {
    const row = node("tr");
    cell(row, label);
    cell(row, item?.status || "Unavailable");
    cell(row, elapsed(item?.elapsed_seconds), "numeric");
    cell(row, rate(item?.resource_rate_usd_per_second), "numeric");
    cell(row, money(item?.handler_resource_proxy_usd), "numeric");
    body.append(row);
  }
  element("cost-table").replaceChildren(table);
  const totals = makeTable(["Recorded total", "Amount (USD)"]);
  for (const [label, value] of [
    ["Worker handlers combined", costs.worker_handler_proxy_total_usd],
    ["Worker and controller handlers combined", costs.combined_handler_resource_proxy_usd],
    ["Actual Modal invoice cost", costs.invoice_cost_usd]
  ]) {
    const row = node("tr");
    cell(row, label);
    cell(row, money(value), "numeric");
    totals.body.append(row);
  }
  element("cost-totals").replaceChildren(totals.table);
  const exclusions = costs.exclusions;
  element("cost-exclusions").textContent = exclusions
    ? `Excluded from the estimate: ${Array.isArray(exclusions) ? exclusions.join("; ") : exclusions}`
    : "The source record does not specify estimate exclusions.";
  element("cost-record").textContent = JSON.stringify(costs, null, 2);
}

function embedProvider(provider) {
  const report = analysis[provider];
  const frame = element("provider-frame");
  const pending = element("inspector-pending");
  frame.hidden = !report;
  pending.hidden = Boolean(report);
  if (!report) {
    pending.replaceChildren(node("h2", "Modal details are pending"), node("p", "The overview retains completion status and complete-cohort metrics. The full Modal task inspector becomes available after both fresh banks complete."));
    return;
  }
  if (activeProvider === provider) return;
  const payload = JSON.stringify(report).replaceAll("&", "\\u0026").replaceAll("<", "\\u003c").replaceAll(">", "\\u003e").replaceAll("\u2028", "\\u2028").replaceAll("\u2029", "\\u2029");
  frame.title = `${report.provider_label || provider} coding tasks and batch details`;
  frame.srcdoc = providerTemplate.replace("__CODING_BATCH_DATA__", () => payload);
  activeProvider = provider;
}

function selectView(view) {
  const isOverview = view === "overview";
  element("overview").hidden = !isOverview;
  element("provider-inspector").hidden = isOverview;
  for (const id of ["overview", "tinker", "modal"]) element(`tab-${id}`).setAttribute("aria-selected", String(id === view));
  if (!isOverview) {
    const label = analysis[view]?.provider_label || view;
    element("inspector-note").textContent = `${label} detail view includes its own support counts, batch charts, task search and expandable original responses. Scroll within the detail view to inspect tasks.`;
    embedProvider(view);
  }
}

const taskCount = analysis.tinker?.tasks?.length;
element("description").textContent = `${taskCount ?? "Fixed"} tasks, the same A/B SDF checkpoints, two fresh Tinker batches and two fresh Modal banks, with historical reference cohorts recorded separately.`;
element("status-line").textContent = analysis.status === "complete"
  ? "All requested Modal generations are saved."
  : `Partial results · ${analysis.progress?.completed_count ?? "—"} of ${analysis.progress?.expected_count ?? "—"} fresh Modal responses saved.`;
element("privacy").textContent = analysis.sharing.redactions;
element("provenance").textContent = JSON.stringify({
  status: analysis.status,
  progress: analysis.progress,
  common_support: overview.common_support,
  provenance: analysis.provenance,
  bootstrap: analysis.bootstrap,
  artifact_sha256: analysis.artifact_sha256,
  source_analysis_sha256: analysis.sharing.source_analysis_sha256
}, null, 2);
if (analysis.metric_definitions) {
  const details = node("details", undefined, "metadata");
  details.append(node("summary", "Recorded analysis definitions"), node("pre", JSON.stringify(analysis.metric_definitions, null, 2)));
  element("definitions").append(details);
}
for (const id of ["overview", "tinker", "modal"]) element(`tab-${id}`).addEventListener("click", () => selectView(id));
element("historical").addEventListener("change", renderCohorts);
element("theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme === "dark" || (!root.dataset.theme && window.matchMedia("(prefers-color-scheme: dark)").matches);
  root.dataset.theme = dark ? "light" : "dark";
  element("theme").textContent = dark ? "Dark mode" : "Light mode";
});
element("download").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(analysis, null, 2)], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  const link = node("a");
  link.href = url;
  link.download = "coding-batches-tinker-modal.json";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
renderProgress();
renderStats();
renderCohorts();
renderProviderComparison();
renderSpread();
renderCosts();
</script>
</body>
</html>"""
