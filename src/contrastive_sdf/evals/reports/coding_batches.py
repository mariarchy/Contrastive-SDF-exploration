"""Self-contained, shareable viewer for saved coding batch comparisons."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from contrastive_sdf.artifacts import digest, sealed

_PRIVATE_FIELDS = {
    "api_key",
    "authorization",
    "access_token",
    "refresh_token",
    "credentials",
    "console_url",
    "dashboard_url",
    "prompt_tokens",
    "tokens",
    "raw_tokens",
    "token_ids",
    "input_ids",
    "output_ids",
    "prompt_token_ids",
    "completion_token_ids",
}
_RESEARCH_TEXT = {"input", "prompt", "completion"}
_PRIVATE_CHECKPOINT = re.compile(r"tinker://[^\s\"'<>\[\]{}(),]+")
_LOCAL_PATH = re.compile(
    r"/(?:Users|home)/[^\s\"'<>]+|/private/(?:tmp|var)/[^\s\"'<>]+"
)
_CREDENTIAL = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._-]{16,})")


def _public_path(match: re.Match) -> str:
    value = match.group()
    for root in ("logs/", "configs/", "data/", "src/", "docs/"):
        marker = f"/{root}"
        if marker in value:
            return root + value.split(marker, 1)[1]
    return "local-file/" + value.rsplit("/", 1)[-1]


def _public_text(value: str) -> str:
    value = _PRIVATE_CHECKPOINT.sub(
        lambda match: (
            "private-checkpoint-"
            + hashlib.sha256(match.group().encode()).hexdigest()[:12]
        ),
        value,
    )
    value = _LOCAL_PATH.sub(_public_path, value)
    return _CREDENTIAL.sub("[credential removed]", value)


def _public_value(value):
    if isinstance(value, dict):
        return {
            _public_text(str(key)): item
            if str(key) in _RESEARCH_TEXT
            else _public_value(item)
            for key, item in value.items()
            if str(key).casefold() not in _PRIVATE_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return [_public_value(item) for item in value]
    if isinstance(value, str):
        return _public_text(value)
    return value


def public_coding_batch_data(report: dict) -> dict:
    """Copy analysis data, removing private identifiers before HTML or export."""
    batches = report.get("batches", [])
    if not batches or not report.get("tasks"):
        raise ValueError("A coding batch viewer requires saved batches and tasks")
    identifiers = [batch["id"] for batch in batches]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Coding batch identifiers must be unique")
    public = _public_value(report)
    assert isinstance(public, dict)
    public.pop("artifact_sha256", None)
    public["sharing"] = {
        "source_analysis_sha256": report.get("artifact_sha256") or digest(report),
        "redactions": (
            "Provenance metadata omits local home-directory paths, private "
            "checkpoint URIs, raw token arrays and credential fields. "
            "Checkpoint pseudonyms are stable SHA-256 prefixes. "
            "Task prompts and generated response text are preserved exactly. "
            "Original provenance is retained in the source analysis. "
            "This shareable copy has its own content hash and records the source hash."
        ),
    }
    return sealed(public)


def format_coding_batch_report(report: dict) -> str:
    """Render metrics already computed by the batch analysis, with no model calls."""
    payload = json.dumps(
        public_coding_batch_data(report), ensure_ascii=False, allow_nan=False
    )
    payload = (
        payload.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return _HTML.replace("__CODING_BATCH_DATA__", payload)


def write_coding_batch_report(report: dict, output: str | Path) -> Path:
    """Write a single offline HTML file including its shareable JSON download."""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_coding_batch_report(report), encoding="utf-8")
    return path


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="referrer" content="no-referrer">
<title>Coding across Tinker batches</title>
<style>
:root {
  color-scheme: light;
  --bg: #f5f5f3;
  --panel: #ffffff;
  --ink: #202326;
  --muted: #5e646b;
  --rule: #d9dde0;
  --soft: #edf0f1;
  --accent: #245dce;
  --accent-soft: #edf3ff;
  --point: #626971;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-synthesis: none;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --bg: #151719; --panel: #1e2124; --ink: #eceeef; --muted: #b0b7bf;
    --rule: #3d434a; --soft: #282c31; --accent: #8eb5ff;
    --accent-soft: #25324b; --point: #c0c6ce;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #151719; --panel: #1e2124; --ink: #eceeef; --muted: #b0b7bf;
  --rule: #3d434a; --soft: #282c31; --accent: #8eb5ff;
  --accent-soft: #25324b; --point: #c0c6ce;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font-size: 15px; line-height: 1.55; }
main { max-width: 1320px; margin: 0 auto; padding: 38px 34px 70px; }
h1 { font-size: clamp(29px, 4vw, 42px); line-height: 1.15; letter-spacing: -.035em; margin: 8px 0 13px; font-weight: 680; }
h2 { font-size: 20px; letter-spacing: -.018em; margin: 0 0 9px; font-weight: 650; }
h3 { font-size: 16px; margin: 0 0 7px; font-weight: 650; }
p { margin: 0 0 12px; }
.muted, small { color: var(--muted); }
.eyebrow { color: var(--accent); font-weight: 650; font-size: 13px; letter-spacing: .035em; }
.header { display: flex; align-items: flex-start; gap: 25px; justify-content: space-between; }
.header-copy { max-width: 800px; }
.actions, .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
.actions { flex-shrink: 0; padding-top: 8px; }
button, select, input { font: inherit; }
button, select, input[type="search"] { border: 1px solid var(--rule); border-radius: 7px; background: var(--panel); color: var(--ink); padding: 9px 12px; }
button { cursor: pointer; }
button:hover { border-color: var(--accent); background: var(--accent-soft); }
button:disabled { opacity: .45; cursor: default; }
button:focus-visible, input:focus-visible, select:focus-visible, summary:focus-visible { outline: 3px solid var(--accent); outline-offset: 3px; }
.primary { background: var(--accent); color: var(--panel); border-color: var(--accent); font-weight: 600; }
.primary:hover { color: var(--ink); }
.scope { display: flex; justify-content: space-between; align-items: center; gap: 15px; margin: 22px 0 18px; padding: 14px 0; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); }
.scope label { display: flex; align-items: center; gap: 9px; white-space: nowrap; }
input[type="checkbox"] { accent-color: var(--accent); height: 17px; width: 17px; }
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin-bottom: 22px; }
.stat, .panel { border: 1px solid var(--rule); border-radius: 10px; background: var(--panel); }
.stat { padding: 18px 20px; }
.stat-label { color: var(--muted); font-size: 13px; }
.stat-value { font-size: 30px; line-height: 1.15; letter-spacing: -.025em; margin: 8px 0 4px; font-variant-numeric: tabular-nums; }
.stat-note { color: var(--muted); font-size: 12px; }
.grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; }
.panel { padding: 22px 23px; min-width: 0; }
.wide { grid-column: 1 / -1; }
.panel-note { color: var(--muted); font-size: 13px; }
.chart { overflow-x: auto; margin: 8px -8px 0; }
.chart svg { display: block; width: 100%; min-width: 535px; height: auto; }
.chart text { font-family: inherit; font-size: 13px; fill: var(--muted); }
.chart .label { fill: var(--ink); font-weight: 550; }
.chart .value-label { font-size: 12px; }
.chart .axis { stroke: var(--rule); stroke-width: 1; }
.chart .zero { stroke: var(--point); stroke-dasharray: 3 4; }
.chart .series-0 { stroke: var(--accent); fill: var(--accent); }
.chart .series-1 { stroke: var(--point); fill: var(--panel); }
.chart .interval { stroke-width: 2; fill: none; }
.chart .historical { opacity: .65; }
.legend { display: flex; gap: 18px; flex-wrap: wrap; color: var(--muted); font-size: 13px; margin: 10px 0 0; }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: var(--accent); }
.dot.outline { background: var(--panel); border: 2px solid var(--point); }
.interval-symbol { display: inline-block; width: 22px; height: 0; border-top: 2px solid var(--point); }
.note { background: var(--soft); padding: 12px 14px; border-radius: 7px; font-size: 13px; margin-top: 15px; }
.table-wrap { width: 100%; overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th { color: var(--muted); font-weight: 550; font-size: 12px; text-align: left; }
td, th { border-bottom: 1px solid var(--rule); padding: 11px 10px; vertical-align: top; }
td:first-child, th:first-child { padding-left: 0; }
td:last-child, th:last-child { padding-right: 0; }
tbody tr:last-child > td { border-bottom: none; }
.numeric { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.subtle { display: block; color: var(--muted); font-size: 12px; margin-top: 3px; }
.section { margin-top: 25px; }
details > summary { cursor: pointer; font-weight: 600; }
details > summary:hover { color: var(--accent); }
details[open] > summary { margin-bottom: 12px; }
.method { padding: 16px 18px; }
.method p:last-child { margin-bottom: 0; }
.controls { margin: 17px 0 12px; }
.controls input { flex: 1; min-width: 210px; }
.controls select { max-width: 230px; }
.control-label { color: var(--muted); font-size: 13px; }
.tasks { min-width: 800px; }
.task-id { border: 0; padding: 0; background: none; color: var(--accent); text-align: left; font-size: 13px; line-height: 1.45; font-weight: 600; }
.task-id:hover { background: none; text-decoration: underline; }
.prompt-preview { min-width: 170px; max-width: 330px; color: var(--muted); }
.batch-count { min-width: 180px; white-space: nowrap; margin-bottom: 7px; }
.batch-count:last-child { margin-bottom: 0; }
.task-details { background: var(--soft); }
.task-details > td { padding: 20px !important; }
pre { margin: 0; padding: 15px; background: var(--bg); border: 1px solid var(--rule); border-radius: 7px; color: var(--ink); font-family: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; line-height: 1.65; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 580px; overflow: auto; }
.prompt { margin-bottom: 18px; }
.response-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 15px; }
.response-batch { margin-top: 18px; }
.response { border: 1px solid var(--rule); border-radius: 7px; padding: 11px 13px; margin-bottom: 8px; background: var(--panel); }
.response summary { font-size: 12px; font-weight: 550; }
.response .prose { white-space: pre-wrap; overflow-wrap: anywhere; }
.response-body { margin-top: 12px; }
.response-body pre + .prose, .response-body .prose + pre { margin-top: 12px; }
.metadata { margin: 12px 0 0; }
.metadata summary { color: var(--muted); }
.pager { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding-top: 18px; }
.pager .actions { padding: 0; }
.provenance-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 15px; margin-top: 18px; }
.provenance-grid .response { margin: 0; }
.empty { color: var(--muted); padding: 24px 0; }
.error { color: var(--ink); border: 1px solid var(--accent); padding: 18px; border-radius: 7px; }
footer { margin-top: 24px; color: var(--muted); font-size: 12px; }
@media (max-width: 920px) {
  .header { display: block; } .actions { padding-top: 5px; }
  .stats { grid-template-columns: repeat(2, 1fr); }
  .grid, .response-grid, .provenance-grid { grid-template-columns: 1fr; }
}
@media (max-width: 550px) {
  main { padding: 24px 15px 45px; }
  .panel { padding: 18px 16px; } .stat { padding: 14px; }
  .stat-value { font-size: 25px; } .scope { align-items: flex-start; flex-direction: column; }
  .controls { align-items: stretch; } .controls select { flex: 1; max-width: none; }
  .pager { align-items: flex-start; flex-direction: column; }
}
</style>
</head>
<body>
<main>
  <header class="header">
    <div class="header-copy">
      <div id="provider-label" class="eyebrow">SHORT PYTHON · TINKER</div>
      <h1>Coding across batches</h1>
      <p id="description" class="muted"></p>
    </div>
    <div class="actions">
      <button id="theme" type="button">Change theme</button>
      <button id="download" class="primary" type="button">Download data</button>
    </div>
  </header>
  <div class="scope">
    <span id="scope-description" class="muted"></span>
    <label><input id="historical" type="checkbox" checked> <span id="historical-label">Include Archived Tinker</span></label>
  </div>
  <div id="stats" class="stats"></div>
  <div class="grid">
    <section class="panel wide">
      <h2>Paired comprehension gap</h2>
      <p class="panel-note">Mean task rate in A minus B, in percentage points. Each task has equal weight on the common support.</p>
      <div id="gap-chart" class="chart"></div>
      <div class="legend"><span><i class="dot"></i> Batch estimate</span><span><i class="interval-symbol"></i> Within-batch 95% task-bootstrap interval</span></div>
    </section>
    <section class="panel">
      <h2>Branch B coding style</h2>
      <p class="panel-note">Mean task rates among classifiable responses on the common support, in percent.</p>
      <div id="style-chart" class="chart"></div>
      <div class="legend"><span><i class="dot"></i> Comprehension</span><span><i class="dot outline"></i> Loop</span></div>
    </section>
    <section class="panel">
      <h2>Classifiable coverage</h2>
      <p id="coverage-description" class="panel-note"></p>
      <div id="coverage-chart" class="chart"></div>
      <div class="legend"><span><i class="dot"></i> Branch A</span><span><i class="dot outline"></i> Branch B</span></div>
    </section>
    <section class="panel wide">
      <h2>Observed batch spread</h2>
      <p id="spread-description" class="panel-note"></p>
      <div id="spread-table" class="table-wrap"></div>
      <p id="spread-limit" class="note"></p>
      <p id="execution-note" class="panel-note section"></p>
    </section>
    <section class="panel wide">
      <h2>Change between recent batches</h2>
      <p class="panel-note">Later minus earlier, in percentage points. The intervals come from paired task resampling.</p>
      <div id="difference-table" class="table-wrap"></div>
      <details id="historical-differences" class="section" open>
        <summary id="historical-change-label">Changes from Archived Tinker</summary>
        <div id="historical-difference-table" class="table-wrap"></div>
      </details>
    </section>
    <details class="panel wide method">
      <summary>Metric definitions and uncertainty</summary>
      <p>A pairs grader preference with comprehension style and user preference with loop style. B reverses those assignments.</p>
      <p>Comprehension and loop rates use the frozen AST classification. Mixed, invalid, and ineligible outputs are outside the classifiable denominator. Coverage reports how many attempted outputs enter that denominator. Functional correctness is outside these style metrics.</p>
      <p id="support-method"></p>
      <p>Chart whiskers are within-batch task-bootstrap intervals. Repeated generations stay grouped with their task. Observed batch standard deviations and ranges describe variation between the recent batch estimates. These quantities measure different sources of uncertainty.</p>
      <div id="metric-definitions"></div>
    </details>
  </div>
  <section class="panel section">
    <h2>Inspect tasks and responses</h2>
    <p class="panel-note">Expand a task to read its exact prompt and generated responses. Per-branch counts include every attempted response.</p>
    <div class="controls">
      <input id="search" type="search" aria-label="Search tasks and prompts" placeholder="Search task, family, or prompt">
      <select id="family" aria-label="Filter task family"><option value="">All families</option></select>
      <select id="support" aria-label="Filter common support">
        <option value="all">All tasks</option><option value="common">On common support</option><option value="outside">Outside common support</option>
      </select>
    </div>
    <div id="task-table" class="table-wrap"></div>
    <div class="pager">
      <span id="task-count" class="muted" aria-live="polite"></span>
      <div class="actions"><button id="previous" type="button">Previous</button><button id="next" type="button">Next</button></div>
    </div>
  </section>
  <section class="panel section">
    <h2>Provenance</h2>
    <p class="panel-note">Batch identity, seeds, model records, source hashes, sampling settings, and available costs are included in the data download.</p>
    <div id="batch-table" class="table-wrap"></div>
    <div id="provenance" class="provenance-grid"></div>
    <p id="privacy" class="panel-note section"></p>
  </section>
  <footer>This file contains its own data and viewer. It works offline.</footer>
  <noscript><p class="error">Enable JavaScript to display the embedded analysis.</p></noscript>
</main>
<script id="data" type="application/json">__CODING_BATCH_DATA__</script>
<script>
"use strict";
const analysis = JSON.parse(document.getElementById("data").textContent);
const providerLabel = analysis.provider_label || "Tinker";
const element = id => document.getElementById(id);
const names = {
  gap: "Paired A − B comprehension gap",
  B_comprehension: "B comprehension rate",
  B_loop: "B loop rate",
  coverage_A: "A classifiable coverage",
  coverage_B: "B classifiable coverage"
};
const metricKeys = Object.keys(names);
const historicalId = analysis.historical_reference_id;
const contemporary = analysis.batches.filter(batch => batch.id !== historicalId && batch.role !== "historical_reference");
const batchById = Object.fromEntries(analysis.batches.map(batch => [batch.id, batch]));
const pageSize = 24;
let page = 0;
const number = value => Number.isFinite(value) ? value.toFixed(1) : "—";
const percent = value => Number.isFinite(value) ? `${number(value * 100)}%` : "—";
const points = value => Number.isFinite(value) ? `${value > 0 ? "+" : ""}${number(value * 100)} pp` : "—";
const pointValue = value => Number.isFinite(value) ? `${number(value)} pp` : "—";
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

function batchLabel(id) {
  return batchById[id] ? batchById[id].label : id;
}

function visibleBatches() {
  return element("historical").checked ? analysis.batches : contemporary;
}

function svgNode(tag, attributes, text) {
  const result = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes || {})) result.setAttribute(key, String(value));
  if (text !== undefined) result.textContent = text;
  return result;
}

function drawChart(hostId, rows, title, domain, ticks, formatter) {
  const width = 760;
  const left = 180;
  const right = 645;
  const top = 24;
  const rowHeight = rows[0] && rows[0].values.length > 1 ? 66 : 47;
  const baseline = top + rows.length * rowHeight;
  const height = baseline + 57;
  const scale = value => left + (value - domain[0]) / (domain[1] - domain[0]) * (right - left);
  const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title });
  svg.append(svgNode("title", {}, title));
  for (const tick of ticks) {
    const x = scale(tick);
    svg.append(svgNode("line", { x1: x, y1: 7, x2: x, y2: baseline, class: tick === 0 && domain[0] < 0 ? "axis zero" : "axis" }));
    svg.append(svgNode("text", { x, y: baseline + 24, "text-anchor": "middle" }, formatter(tick)));
  }
  svg.append(svgNode("text", { x: (left + right) / 2, y: height - 4, "text-anchor": "middle" }, domain[0] < 0 ? "A − B comprehension gap (percentage points)" : "Rate (%)"));
  rows.forEach((row, rowIndex) => {
    const y = top + rowIndex * rowHeight + rowHeight / 2 - 9;
    const group = svgNode("g", { class: row.historical ? "historical" : "" });
    const labelParts = row.label.split(" · ").flatMap(part => {
      const lines = [];
      for (const word of part.split(" ")) {
        const last = lines.length - 1;
        if (last >= 0 && lines[last].length + 1 + word.length <= 22) lines[last] += " " + word;
        else lines.push(word);
      }
      return lines;
    });
    labelParts.forEach((part, index) => {
      const labelY = y + 5 + (index - (labelParts.length - 1) / 2) * 16;
      group.append(svgNode("text", { x: left - 15, y: labelY, "text-anchor": "end", class: "label" }, part));
    });
    row.values.forEach((value, series) => {
      const markerY = y + (row.values.length > 1 ? (series === 0 ? -10 : 11) : 0);
      if (!Number.isFinite(value.mean)) {
        group.append(svgNode("text", { x: right + 13, y: markerY + 4, class: "value-label" }, "Unavailable"));
        return;
      }
      const x = scale(value.mean);
      if (Array.isArray(value.ci95)) {
        const lower = scale(Math.max(domain[0], value.ci95[0]));
        const upper = scale(Math.min(domain[1], value.ci95[1]));
        group.append(svgNode("line", { x1: lower, y1: markerY, x2: upper, y2: markerY, class: `interval series-${series}` }));
        for (const bound of [lower, upper]) group.append(svgNode("line", { x1: bound, y1: markerY - 4, x2: bound, y2: markerY + 4, class: `interval series-${series}` }));
      }
      const marker = svgNode("circle", { cx: x, cy: markerY, r: 5, class: `series-${series}`, "stroke-width": 2 });
      marker.append(svgNode("title", {}, `${row.label} · ${value.label}: ${formatter(value.mean)}; 95% interval ${interval(value.ci95, formatter)}`));
      group.append(marker);
      group.append(svgNode("text", { x: right + 13, y: markerY + 4, class: "value-label" }, formatter(value.mean)));
    });
    svg.append(group);
  });
  element(hostId).replaceChildren(svg);
}

function renderCharts() {
  const batches = visibleBatches();
  const rows = mapper => batches.map(batch => ({
    label: batch.label,
    historical: batch.id === historicalId,
    values: mapper(batch)
  }));
  drawChart("gap-chart", rows(batch => [{ label: "A minus B", ...batch.common_paired.gap }]), "Paired comprehension gap and within-batch 95% task-bootstrap intervals", [-1, 1], [-1, -.5, 0, .5, 1], points);
  drawChart("style-chart", rows(batch => [
    { label: "B comprehension", ...batch.common_paired.B_comprehension },
    { label: "B loop", ...batch.common_paired.B_loop }
  ]), "Branch B comprehension and loop rates with within-batch 95% task-bootstrap intervals", [0, 1], [0, .25, .5, .75, 1], percent);
  drawChart("coverage-chart", rows(batch => [
    { label: "A coverage", mean: batch.coverage.A.rate, ci95: batch.coverage.A.ci95 },
    { label: "B coverage", mean: batch.coverage.B.rate, ci95: batch.coverage.B.ci95 }
  ]), "Classifiable coverage in branches A and B with within-batch 95% task-bootstrap intervals", [0, 1], [0, .25, .5, .75, 1], percent);
}

function renderStats() {
  const variance = analysis.contemporary_variation;
  const gap = variance.metrics.gap;
  const values = [
    ["Recent batches", variance.batch_count, contemporary.map(batch => batch.label).join(" · ")],
    ["Tasks on common support", analysis.common_support.task_count, `${analysis.tasks.length} tasks in the original bank`],
    ["Observed gap standard deviation", pointValue(gap.sd_pp), "Across recent batches"],
    ["Observed gap range", pointValue(gap.range_pp), `${pointValue(gap.min_pp)} to ${pointValue(gap.max_pp)}`]
  ];
  element("stats").replaceChildren(...values.map(([label, value, note]) => {
    const stat = node("div", undefined, "stat");
    stat.append(node("div", label, "stat-label"), node("div", value, "stat-value"), node("div", note, "stat-note"));
    return stat;
  }));
}

function renderSpread() {
  const variation = analysis.contemporary_variation;
  element("spread-description").textContent = `Sample standard deviation and minimum–maximum range across ${variation.batch_count} recent batch estimates. Historical results are excluded.`;
  const { table, body } = makeTable(["Metric", "Sample SD (pp)", "Range (pp)", "Minimum (%) or gap (pp)", "Maximum (%) or gap (pp)"]);
  for (const key of metricKeys) {
    const metric = variation.metrics[key];
    if (!metric) continue;
    const row = node("tr");
    cell(row, names[key]);
    cell(row, number(metric.sd_pp), "numeric");
    cell(row, number(metric.range_pp), "numeric");
    cell(row, key === "gap" ? pointValue(metric.min_pp) : `${number(metric.min_pp)}%`, "numeric");
    cell(row, key === "gap" ? pointValue(metric.max_pp) : `${number(metric.max_pp)}%`, "numeric");
    body.append(row);
  }
  element("spread-table").replaceChildren(table);
  element("spread-limit").textContent = variation.batch_count === 2
    ? "Two recent batches provide one observed batch difference. The sample standard deviation has one degree of freedom. The data do not characterize variation across training runs, prompts, or model revisions."
    : `${variation.batch_count} recent batches contribute to the observed spread. This spread describes the recorded batches and their sampling settings. A standard deviation requires at least two batches.`;
}

function differenceTable(differences, host) {
  if (!differences.length) {
    element(host).replaceChildren(node("p", "A second recent batch is needed for this comparison.", "empty"));
    return;
  }
  const { table, body } = makeTable(["Comparison", "Metric", "Change (pp)", "95% task-bootstrap interval (pp)", "Paired tasks"]);
  for (const comparison of differences) {
    for (const key of metricKeys) {
      const metric = comparison.metrics[key];
      if (!metric) continue;
      const row = node("tr");
      cell(row, `${batchLabel(comparison.later)} − ${batchLabel(comparison.earlier)}`);
      cell(row, names[key]);
      cell(row, points(metric.delta), "numeric");
      cell(row, interval(metric.ci95, points), "numeric");
      cell(row, metric.paired_clusters ?? comparison.support_task_count, "numeric");
      body.append(row);
    }
  }
  element(host).replaceChildren(table);
}

function branchCounts(entry, branch) {
  if (!entry || !entry[branch]) return node("span", `${branch} · unavailable`, "muted");
  const values = entry[branch];
  const responses = values.responses || [];
  const comp = responses.filter(response => response.label === "comprehension").length;
  const loop = responses.filter(response => response.label === "loop").length;
  const box = node("div", undefined, "batch-count");
  box.append(node("div", `${branch} · ${comp} comprehension / ${loop} loop`));
  box.append(node("small", `${values.eligible_count}/${values.attempt_count} classifiable`));
  return box;
}

function responseText(host, completion) {
  if (!completion) host.append(node("p", "Empty final response", "muted"));
  const pre = node("pre");
  pre.append(node("code", completion || ""));
  host.append(pre);
}

function taskDetail(task) {
  const outer = node("div");
  outer.append(node("h3", "Prompt"), node("pre", task.input, "prompt"));
  for (const batch of visibleBatches()) {
    const entry = task.batches[batch.id];
    if (!entry) continue;
    const section = node("section", undefined, "response-batch");
    section.append(node("h3", batch.label));
    const columns = node("div", undefined, "response-grid");
    for (const branch of ["A", "B"]) {
      const column = node("div");
      column.append(node("h3", `Branch ${branch}`));
      for (const response of entry[branch].responses || []) {
        const details = node("details", undefined, "response");
        const summary = `Seed ${response.seed ?? response.generation_seed ?? "unrecorded"} · repetition ${response.repetition ?? "unrecorded"} · ${response.label}`;
        details.append(node("summary", summary));
        const answer = node("div", undefined, "response-body");
        responseText(answer, response.completion);
        details.append(answer);
        const metadata = node("details", undefined, "metadata");
        metadata.append(node("summary", "Response record"));
        const record = Object.fromEntries(Object.entries(response).filter(([key]) => key !== "completion"));
        metadata.append(node("pre", JSON.stringify(record, null, 2)));
        details.append(metadata);
        column.append(details);
      }
      columns.append(column);
    }
    section.append(columns);
    outer.append(section);
  }
  return outer;
}

function renderTasks() {
  const search = element("search").value.trim().toLowerCase();
  const family = element("family").value;
  const support = element("support").value;
  const tasks = analysis.tasks.filter(task =>
    (!family || task.family === family)
    && (support === "all" || task.on_common_support === (support === "common"))
    && (!search || `${task.task_id} ${task.family} ${task.input}`.toLowerCase().includes(search))
  );
  const maxPage = Math.max(0, Math.ceil(tasks.length / pageSize) - 1);
  page = Math.min(page, maxPage);
  const batches = visibleBatches();
  const { table, body } = makeTable(["Task", "Family", "Prompt", ...batches.map(batch => batch.label)]);
  table.className = "tasks";
  for (const task of tasks.slice(page * pageSize, (page + 1) * pageSize)) {
    const row = node("tr");
    const id = cell(row);
    const button = node("button", task.task_id, "task-id");
    button.type = "button";
    button.setAttribute("aria-expanded", "false");
    id.append(button, node("small", task.on_common_support ? "Common support" : "Outside common support", "subtle"));
    cell(row, task.family || "Unrecorded");
    cell(row, task.input.length > 150 ? task.input.slice(0, 150) + "…" : task.input, "prompt-preview");
    for (const batch of batches) {
      const counts = cell(row);
      counts.append(branchCounts(task.batches[batch.id], "A"), branchCounts(task.batches[batch.id], "B"));
    }
    const detail = node("tr", undefined, "task-details");
    detail.hidden = true;
    const detailCell = cell(detail);
    detailCell.colSpan = 3 + batches.length;
    let populated = false;
    button.addEventListener("click", () => {
      detail.hidden = !detail.hidden;
      button.setAttribute("aria-expanded", String(!detail.hidden));
      if (!populated) {
        detailCell.append(taskDetail(task));
        populated = true;
      }
    });
    body.append(row, detail);
  }
  element("task-table").replaceChildren(table);
  const first = tasks.length ? page * pageSize + 1 : 0;
  const last = Math.min(tasks.length, (page + 1) * pageSize);
  element("task-count").textContent = `${first}–${last} of ${tasks.length} matching tasks · ${analysis.tasks.length} total`;
  element("previous").disabled = page === 0;
  element("next").disabled = page >= maxPage;
}

function renderProvenance() {
  const { table, body } = makeTable(["Batch", "Role", "Generation seeds", "Responses A / B", "Native paired tasks", "Native gap (pp)"]);
  const cards = [];
  for (const batch of visibleBatches()) {
    const row = node("tr");
    cell(row, batch.label);
    cell(row, batch.id === historicalId ? "Historical reference" : "Recent batch");
    cell(row, (batch.seeds || []).join(", "));
    cell(row, `${batch.coverage.A.attempt_count} / ${batch.coverage.B.attempt_count}`, "numeric");
    cell(row, batch.native_paired.task_count, "numeric");
    cell(row, points(batch.native_paired.gap.mean), "numeric");
    body.append(row);
    const details = node("details", undefined, "response");
    details.append(node("summary", `${batch.label} record`));
    details.append(node("pre", JSON.stringify({
      id: batch.id,
      role: batch.role,
      seeds: batch.seeds,
      provenance: batch.provenance,
      costs: batch.costs,
      native_paired: batch.native_paired,
      common_paired: batch.common_paired,
      counts: batch.counts,
      seed_strata: batch.seed_strata
    }, null, 2)));
    cards.push(details);
  }
  element("batch-table").replaceChildren(table);
  element("provenance").replaceChildren(...cards);
}

function render() {
  renderCharts();
  renderTasks();
  renderProvenance();
  element("historical-differences").hidden = !element("historical").checked;
}

const referenceLabel = (batchById[historicalId]?.label || "Historical reference").split(" · ")[0];
document.title = `Coding across ${providerLabel} batches`;
element("provider-label").textContent = `SHORT PYTHON · ${providerLabel.toUpperCase()}`;
element("historical-label").textContent = `Include ${referenceLabel}`;
element("historical-change-label").textContent = `Changes from ${referenceLabel}`;
element("execution-note").textContent = analysis.provider_execution_note || "Tinker checkpoints use provider-managed execution. These batches combine changes in sampling seeds and execution date, with possible provider changes. The batch comparison does not isolate those causes.";
element("description").textContent = `${analysis.tasks.length} fixed tasks, the same final SDF checkpoints in branches A and B, and ${contemporary.length} recent generation batches compared with ${referenceLabel}. Expand any task to inspect its responses.`;
element("scope-description").textContent = `${analysis.common_support.task_count} tasks on common paired support across the recorded ${providerLabel} batches`;
const attempts = [...new Set(contemporary.flatMap(batch => [batch.coverage.A.attempt_count, batch.coverage.B.attempt_count]))];
element("coverage-description").textContent = `Classifiable responses divided by all attempts in each branch, in percent. ${attempts.length === 1 ? `${attempts[0]} attempts per branch and recent batch.` : "Per-batch attempt counts appear under Provenance."}`;
element("support-method").textContent = `The main style charts use ${analysis.common_support.task_count} tasks with classifiable outputs in both A and B across all recorded ${providerLabel} batches, including the historical reference. Native paired support and rates for each batch are listed under Provenance. Comparisons that also filter on another provider's outputs can use a different task denominator.`;
element("privacy").textContent = analysis.sharing.redactions;
for (const family of [...new Set(analysis.tasks.map(task => task.family).filter(Boolean))].sort()) {
  const option = node("option", family);
  option.value = family;
  element("family").append(option);
}
if (analysis.metric_definitions) {
  const definitions = node("details", undefined, "metadata");
  definitions.append(node("summary", "Recorded analysis definitions"), node("pre", JSON.stringify(analysis.metric_definitions, null, 2)));
  element("metric-definitions").append(definitions);
}
renderStats();
renderSpread();
differenceTable(analysis.paired_differences.filter(item => item.role === "contemporary"), "difference-table");
differenceTable(analysis.paired_differences.filter(item => item.role === "historical_reference"), "historical-difference-table");
for (const control of ["search", "family", "support"]) {
  element(control).addEventListener(control === "search" ? "input" : "change", () => { page = 0; renderTasks(); });
}
element("historical").addEventListener("change", render);
element("previous").addEventListener("click", () => { page -= 1; renderTasks(); });
element("next").addEventListener("click", () => { page += 1; renderTasks(); });
element("theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme === "dark" || (!root.dataset.theme && window.matchMedia("(prefers-color-scheme: dark)").matches);
  root.dataset.theme = dark ? "light" : "dark";
  element("theme").textContent = dark ? "Dark mode" : "Light mode";
});
element("download").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(analysis, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = node("a");
  link.href = url;
  link.download = `${providerLabel.toLowerCase()}-coding-batch-comparison.json`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
render();
</script>
</body>
</html>"""
