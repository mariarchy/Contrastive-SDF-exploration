// Exercise complete and partial combined reports without a browser or network.
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const html = fs.readFileSync(process.argv[2], "utf8");
const scripts = [...html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const data = JSON.parse(scripts.find(script => script[1].includes('id="data"'))[2]);
class Element {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.listeners = {};
    this.attributes = {};
    this.dataset = {};
    this.checked = false;
    this.hidden = false;
    this._text = "";
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map(child => child.textContent || "").join(""); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this._text = ""; this.children = children; }
  setAttribute(key, value) { this.attributes[key] = value; }
  addEventListener(key, value) { this.listeners[key] = value; }
  click() { this.clicked = true; }
  remove() { this.removed = true; }
}
const elements = Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(match => [match[1], new Element("div")]));
for (const script of scripts.filter(item => item[1].includes("application/json"))) {
  const id = script[1].match(/id="([^"]+)"/)[1];
  elements[id].textContent = script[2];
}
elements.historical.checked = true;
const root = new Element("html");
const body = new Element("body");
let download;
const context = vm.createContext({
  document: {
    getElementById(id) { assert.ok(elements[id], id); return elements[id]; },
    createElement: tag => new Element(tag),
    createElementNS: (_, tag) => new Element(tag),
    documentElement: root,
    body
  },
  window: {matchMedia: () => ({matches: false})},
  Blob,
  URL: {createObjectURL(blob) { download = blob; return "blob:offline"; }, revokeObjectURL() {}},
  setTimeout: callback => callback()
});
for (const script of scripts.filter(item => !item[1].includes("application/json"))) vm.runInContext(script[2], context);
const walk = item => [item, ...item.children.flatMap(walk)];
const points = id => walk(elements[id]).filter(item => item.tagName === "circle");
if (data.cost_estimate) {
  assert.equal(elements["cost-panel"].hidden, false);
  assert.ok(elements["cost-totals"].textContent.includes("Actual Modal invoice cost"));
  const rows = walk(elements["cost-totals"]).filter(item => item.tagName === "tr" && item.children[0]?.tagName === "td");
  const values = [data.cost_estimate.worker_handler_proxy_total_usd, data.cost_estimate.combined_handler_resource_proxy_usd, data.cost_estimate.invoice_cost_usd];
  for (const [index, value] of values.entries()) {
    assert.equal(rows[index].children[1].textContent, Number.isFinite(value) ? `$${value.toFixed(4)}` : "Unavailable");
  }
  const workerB = walk(elements["cost-table"]).find(item => item.tagName === "tr" && item.children[0]?.textContent === "Worker B");
  if (!Number.isFinite(data.cost_estimate.workers?.B?.handler_resource_proxy_usd)) assert.equal(workerB.children.at(-1).textContent, "Unavailable");
} else {
  assert.equal(elements["cost-panel"].hidden, true);
}
assert.equal(elements.progress.children.length, data.progress.banks.length);
assert.equal(elements.stats.children.length, 4);
for (const bank of data.progress.banks) {
  assert.ok(elements.progress.textContent.includes(`${bank.completed_count} / ${bank.expected_count}`));
  for (const branch of ["A", "B"]) assert.ok(elements.progress.textContent.includes(`${branch} · ${bank.branches[branch].completed_count}/${bank.branches[branch].expected_count}`));
}
if (data.status === "complete") {
  assert.equal(elements["shared-charts"].hidden, false);
  assert.equal(points("gap-chart").length, data.overview.cohorts.length);
  assert.equal(points("style-chart").length, data.overview.cohorts.length * 2);
  assert.ok(elements["provider-comparison"].textContent.includes("Modal − Tinker"));
  elements.historical.checked = false;
  elements.historical.listeners.change();
  assert.equal(points("gap-chart").length, data.overview.cohorts.filter(cohort => cohort.role === "contemporary").length);
} else {
  assert.equal(elements["shared-charts"].hidden, true);
  assert.equal(points("gap-chart").length, 0);
  assert.ok(elements["status-line"].textContent.includes("Partial results"));
  assert.ok(elements["cohort-table"].textContent.includes("Native tasks"));
  assert.ok(elements["provider-comparison"].textContent.includes("requires both complete"));
  assert.ok(!elements["spread-table"].textContent.includes("Modal"));
  for (const bank of data.progress.banks.filter(bank => bank.budget_status)) assert.ok(elements.progress.textContent.includes(bank.budget_status));
}
elements["tab-tinker"].listeners.click();
assert.equal(elements.overview.hidden, true);
assert.equal(elements["provider-inspector"].hidden, false);
assert.equal(elements["provider-frame"].hidden, false);
const providerHtml = elements["provider-frame"].srcdoc;
const providerPayload = providerHtml.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
assert.equal(JSON.parse(providerPayload).provider_label, "Tinker");
assert.ok(providerHtml.includes("function renderTasks()"));
elements["tab-modal"].listeners.click();
if (data.modal) {
  const modalPayload = elements["provider-frame"].srcdoc.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
  assert.equal(JSON.parse(modalPayload).provider_label, "Modal");
} else {
  assert.equal(elements["provider-frame"].hidden, true);
  assert.equal(elements["inspector-pending"].hidden, false);
}
elements["tab-overview"].listeners.click();
assert.equal(elements.overview.hidden, false);
assert.equal(elements["provider-inspector"].hidden, true);
elements.theme.listeners.click();
assert.equal(root.dataset.theme, "dark");
elements.theme.listeners.click();
assert.equal(root.dataset.theme, "light");
elements.download.listeners.click();
assert.deepEqual(JSON.parse(await download.text()), data);
assert.ok(body.children.some(item => item.download === "coding-batches-tinker-modal.json" && item.clicked));
assert.equal(walk(elements["cohort-table"]).filter(item => item.innerHTML).length, 0);
console.log("Combined viewer passed charts, status counts, partial-result limits, provider tabs, themes, and JSON download.");
