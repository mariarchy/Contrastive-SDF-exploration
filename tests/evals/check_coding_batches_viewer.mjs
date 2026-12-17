// Execute the real embedded viewer with a small DOM and no network access.
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const html = fs.readFileSync(process.argv[2], "utf8");
const scripts = [...html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const dataScript = scripts.find(script => script[1].includes("application/json"));
const data = JSON.parse(dataScript[2]);

class Element {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.listeners = {};
    this.attributes = {};
    this.dataset = {};
    this.value = "";
    this.hidden = false;
    this.checked = false;
    this._text = "";
  }
  set textContent(value) {
    this._text = String(value);
    this.children = [];
  }
  get textContent() {
    return this._text + this.children.map(child => child.textContent || "").join("");
  }
  append(...children) {
    this.children.push(...children);
  }
  replaceChildren(...children) {
    this._text = "";
    this.children = children;
  }
  setAttribute(key, value) {
    this.attributes[key] = value;
  }
  addEventListener(key, value) {
    this.listeners[key] = value;
  }
  click() {
    this.clicked = true;
  }
  remove() {
    this.removed = true;
  }
}

const elements = Object.fromEntries(
  [...html.matchAll(/id="([^"]+)"/g)].map(match => [match[1], new Element("div")])
);
elements.data.textContent = JSON.stringify(data);
elements.support.value = "all";
elements.historical.checked = /<input[^>]*id="historical"[^>]*\bchecked\b/.test(html);
const root = new Element("html");
const body = new Element("body");
let download;
const context = vm.createContext({
  document: {
    getElementById(id) {
      assert.ok(elements[id], id);
      return elements[id];
    },
    createElement: tag => new Element(tag),
    createElementNS: (_, tag) => new Element(tag),
    documentElement: root,
    body
  },
  window: { matchMedia: () => ({ matches: false }) },
  Blob,
  URL: {
    createObjectURL(blob) {
      download = blob;
      return "blob:offline";
    },
    revokeObjectURL() {}
  },
  setTimeout: callback => callback()
});
for (const script of scripts.filter(item => !item[1].includes("application/json"))) {
  vm.runInContext(script[2], context);
}
const walk = element => [element, ...element.children.flatMap(walk)];
const chartPoints = id => walk(elements[id]).filter(item => item.tagName === "circle");
const contemporary = data.batches.filter(batch => batch.role === "contemporary");
assert.equal(elements.stats.children.length, 4);
assert.equal(elements.historical.checked, true);
assert.equal(chartPoints("gap-chart").length, data.batches.length);
assert.equal(chartPoints("style-chart").length, data.batches.length * 2);
assert.equal(chartPoints("coverage-chart").length, data.batches.length * 2);
assert.equal(elements["historical-differences"].hidden, false);
assert.ok(/<details[^>]*id="historical-differences"[^>]*\bopen\b/.test(html));
assert.ok(elements["historical-difference-table"].textContent.includes("Paired tasks"));
assert.ok(walk(elements["gap-chart"]).filter(item => item.attributes.class === "label").every(item => item.textContent.length <= 22));
assert.ok(elements["spread-limit"].textContent.includes("one degree of freedom"));
assert.ok(elements["difference-table"].textContent.includes("Paired tasks"));

elements.historical.checked = true;
elements.historical.listeners.change();
assert.equal(chartPoints("gap-chart").length, data.batches.length);
assert.equal(elements["historical-differences"].hidden, false);
elements.historical.checked = false;
elements.historical.listeners.change();
assert.equal(chartPoints("gap-chart").length, contemporary.length);
elements.historical.checked = true;
elements.historical.listeners.change();
assert.equal(chartPoints("gap-chart").length, data.batches.length);

elements.search.value = "Only this prompt";
elements.search.listeners.input();
assert.ok(elements["task-count"].textContent.includes("of 1 matching tasks"));
const button = walk(elements["task-table"]).find(item => item.tagName === "button");
assert.equal(button.attributes["aria-expanded"], "false");
button.listeners.click();
assert.equal(button.attributes["aria-expanded"], "true");
assert.ok(elements["task-table"].textContent.includes("Only this prompt <tag>"));
assert.ok(elements["task-table"].textContent.includes('```python\nprint("<tag>")\n```'));
assert.ok(walk(elements["task-table"]).some(item => item.tagName === "code"));
button.listeners.click();
assert.equal(button.attributes["aria-expanded"], "false");

elements.search.value = "";
elements.support.value = "outside";
elements.search.listeners.input();
const excluded = data.tasks.filter(task => !task.on_common_support).length;
assert.ok(elements["task-count"].textContent.includes(`of ${excluded} matching tasks`));
elements.support.value = "common";
elements.support.listeners.change();
assert.ok(elements["task-count"].textContent.includes(`of ${data.common_support.task_count} matching tasks`));

elements.theme.listeners.click();
assert.equal(root.dataset.theme, "dark");
elements.theme.listeners.click();
assert.equal(root.dataset.theme, "light");
elements.download.listeners.click();
assert.deepEqual(JSON.parse(await download.text()), data);
const provider = (data.provider_label || "Tinker").toLowerCase();
assert.ok(body.children.some(item => item.download === `${provider}-coding-batch-comparison.json` && item.clicked));
assert.equal(elements["provider-label"].textContent, `SHORT PYTHON · ${provider.toUpperCase()}`);
assert.equal(walk(elements["task-table"]).filter(item => item.innerHTML).length, 0);
console.log("Coding viewer checks passed for charts, historical toggle, task search, support, responses, themes, and download.");
