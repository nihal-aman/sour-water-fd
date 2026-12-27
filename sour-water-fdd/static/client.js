"use strict";

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const PAGE = 30;
const labels = {
  within_baseline: "Within baseline",
  alert: "Persistent alert",
  watch: "Watch",
  unscored: "Unscored",
};
const state = { model: null, result: null, group: "", filter: "attention", page: 0, selected: null };

function node(tag, content, cls) {
  const element = document.createElement(tag);
  if (content != null) element.textContent = content;
  if (cls) element.className = cls;
  return element;
}

function human(value) {
  return value ? value.replaceAll("_", " ") : "—";
}
function groupKey(row) { return row.unit + "/" + row.mode; }
function series() { return state.result?.rows.filter((row) => groupKey(row) === state.group) ?? []; }
function showError(message) {
  byId("error").hidden = !message;
  byId("error").textContent = message ?? "";
}
async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw Error(typeof error.detail === "string" ? error.detail : "Service returned " + response.status);
  }
  return response.json();
}

function inspection(row) {
  state.selected = row;
  const detail = byId("detail");
  detail.replaceChildren(node("h3", "Measurement evidence"));
  if (!row) {
    detail.append(node("p", "Select a result to inspect it."));
    return;
  }
  detail.append(node("p", labels[row.status] + " · " + row.timestamp.replace("+00:00", "Z")));
  if (row.reason) detail.append(node("p", human(row.reason)));
  if (row.diagnosis) detail.append(node("p", "Hypothesis · " + human(row.diagnosis)));
  for (const evidence of row.evidence) {
    const line = node("div", null, "readout");
    line.append(node("strong", human(evidence.tag)),
      node("span", human(evidence.feature) + " · " + (evidence.deviation > 0 ? "+" : "") + number.format(evidence.deviation) + " scaled units"));
    detail.append(line);
  }
  if (row.candidates.length) {
    detail.append(node("h4", "Nearest labeled signatures"));
    for (const candidate of row.candidates) {
      detail.append(node("p", human(candidate.label) + " · " + number.format(candidate.distance)
        + (candidate.within_profile ? " · within signature distance" : " · outside signature distance")));
    }
  }
}

function renderTable() {
  const rows = series().filter((row) => state.filter === "all"
    || (state.filter === "attention" ? row.status !== "within_baseline" : row.status === state.filter));
  const body = byId("rows");
  body.replaceChildren();
  if (!rows.length) {
    const cell = node("td", "No samples match this filter.");
    cell.colSpan = 4;
    const line = node("tr");
    line.append(cell);
    body.append(line);
  }
  for (const row of rows.slice(state.page * PAGE, (state.page + 1) * PAGE)) {
    const line = node("tr");
    const link = node("button", row.timestamp.replace("T", " ").replace("+00:00", ""), "row-button");
    link.type = "button";
    link.setAttribute("aria-pressed", String(row === state.selected));
    link.addEventListener("click", () => {
      body.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      link.setAttribute("aria-pressed", "true");
      inspection(row);
    });
    const stamp = node("td");
    stamp.append(link);
    const status = node("td");
    status.append(node("span", labels[row.status], "pill " + row.status));
    line.append(stamp, status, node("td", human(row.diagnosis)),
      node("td", row.score === null ? "—" : number.format(row.score / row.threshold)));
    body.append(line);
  }
  byId("pages").hidden = rows.length <= PAGE;
  const pages = Math.max(1, Math.ceil(rows.length / PAGE));
  byId("pageCount").textContent = (state.page + 1) + " / " + pages;
  byId("previous").disabled = state.page <= 0;
  byId("next").disabled = state.page >= pages - 1;
}

function plot() {
  const canvas = byId("chart");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const rows = series();
  const left = 46, right = width - 14, top = 14, bottom = height - 31;
  if (!rows.length || width < 140) return;
  const starts = Date.parse(rows[0].timestamp);
  const ends = Date.parse(rows.at(-1).timestamp);
  const rawMax = rows.reduce((max, row) => row.score === null ? max : Math.max(max, row.score / row.threshold), 2);
  const cap = Math.log1p(rawMax);
  const x = (stamp) => left + (Date.parse(stamp) - starts) / Math.max(1, ends - starts) * (right - left);
  const y = (ratio) => bottom - Math.log1p(ratio) / cap * (bottom - top);
  const rule = (height, color) => {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(left, height);
    ctx.lineTo(right, height);
    ctx.stroke();
  };
  ctx.font = "11px system-ui";
  ctx.fillStyle = "#526476";
  for (const tick of [0, 1, rawMax]) {
    rule(y(tick), tick === 1 ? "#a76a19" : "#d9e3e9");
    ctx.fillText(number.format(tick), 3, y(tick) + 4);
  }
  ctx.fillText(rows[0].timestamp.slice(5, 16).replace("T", " "), left, height - 7);
  const endLabel = rows.at(-1).timestamp.slice(5, 16).replace("T", " ");
  ctx.fillText(endLabel, right - ctx.measureText(endLabel).width, height - 7);
  ctx.strokeStyle = "#136d74";
  ctx.beginPath();
  let previous = null;
  for (const row of rows) {
    if (row.score === null) {
      previous = null;
      continue;
    }
    const pos = [x(row.timestamp), y(row.score / row.threshold)];
    if (!previous || previous.episode !== row.episode) ctx.moveTo(...pos);
    else ctx.lineTo(...pos);
    previous = row;
  }
  ctx.stroke();
  ctx.fillStyle = "#af3c32";
  for (const row of rows) {
    if (row.status === "alert") ctx.fillRect(x(row.timestamp) - 1, y(row.score / row.threshold) - 2, 3, 3);
  }
}

function selectView() {
  state.page = 0;
  inspection(null);
  renderTable();
  plot();
}

async function replay(action) {
  showError(null);
  byId("demo").disabled = true;
  byId("csv").disabled = true;
  byId("info").textContent = "Scoring telemetry…";
  try {
    state.result = await action();
    const result = state.result;
    const groups = [...new Set(result.rows.map(groupKey))];
    state.group = groups[0];
    byId("group").replaceChildren(...groups.map((group) => node("option", group)));
    const count = result.counts;
    byId("scored").textContent = number.format(result.rows.length - (count.unscored || 0));
    byId("alerts").textContent = number.format(count.alert || 0);
    byId("watch").textContent = number.format(count.watch || 0);
    byId("unscored").textContent = number.format(count.unscored || 0);
    for (const id of ["group", "filter", "export"]) byId(id).disabled = false;
    byId("info").textContent = number.format(result.rows.length) + " samples processed";
    selectView();
  } catch (error) {
    showError(error.message);
    byId("info").textContent = "Replay failed";
  } finally {
    byId("demo").disabled = !state.model.bundled_demo;
    byId("csv").disabled = false;
  }
}

byId("demo").addEventListener("click", () => replay(() => request("/api/v1/demo")));
byId("csv").addEventListener("change", (event) => {
  const selected = event.target.files[0];
  event.target.value = "";
  if (selected) replay(() => request("/api/v1/replay", {
    method: "POST", headers: { "Content-Type": "text/csv" }, body: selected,
  }));
});
byId("group").addEventListener("change", event => { state.group = event.target.value; selectView(); });
byId("filter").addEventListener("change", event => { state.filter = event.target.value; selectView(); });
byId("previous").addEventListener("click", () => { state.page--; renderTable(); });
byId("next").addEventListener("click", () => { state.page++; renderTable(); });
window.addEventListener("resize", plot);
byId("export").addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(state.result, null, 2)], { type: "application/json" }));
  const link = node("a");
  link.href = url;
  link.download = "sour-water-replay.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

async function boot() {
  try {
    state.model = await request("/api/v1/model");
    const model = state.model;
    byId("source").textContent = model.source === "synthetic" ? "Synthetic evaluation" : "Site candidate · validation required";
    byId("demo").hidden = !model.bundled_demo;
    byId("demo").disabled = !model.bundled_demo;
    byId("uploadLabel").hidden = model.source === "synthetic";
    byId("csv").hidden = model.source === "synthetic";
    byId("info").textContent = model.groups.length + " supported unit/mode combinations";
    byId("model").append(node("p", model.profile.name + " · model " + model.version.slice(0, 12)));
    for (const group of model.groups) {
      byId("model").append(node("p", group.unit + " / " + group.mode + " · " + group.calibration_windows
        + " normal calibration windows · " + (group.fault_labels.map(human).join(", ") || "anomaly detection only")));
    }
    for (const note of model.notes) byId("model").append(node("p", note));
    if (model.bundled_demo) {
      const evaluation = (await request("/api/v1/demo/evaluation")).overall;
      byId("evaluation").append(node("h3", "Held-out synthetic replay"), node("p",
        evaluation.detected_incidents + " of " + evaluation.fault_incidents + " incidents detected · "
        + evaluation.false_alert_events + " false alert events · " + number.format(evaluation.coverage * 100) + "% scored"));
    }
  } catch (error) {
    showError(error.message);
    byId("info").textContent = "Model information unavailable";
  }
}
boot();
