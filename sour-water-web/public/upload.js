"use strict";

(() => {
  const section = document.getElementById("classifier");
  const file = document.getElementById("standardized-file");
  const form = document.getElementById("classifier-form");
  const run = document.getElementById("classifier-run");
  const status = document.getElementById("classifier-status");
  const list = document.getElementById("classifier-results");
  const results = document.getElementById("classifier-output");
  const exportButton = document.getElementById("classifier-export");
  const page = document.getElementById("classifier-page");
  const back = document.getElementById("classifier-back");
  const next = document.getElementById("classifier-next");
  const label = value => value === 0 ? "Normal operation" : "Fault class " + value;
  let data;
  let index = 0;
  const pageSize = 30;
  let busy = false;
  function message(value, error = false) {
    status.textContent = value;
    status.classList.toggle("input-error", error);
  }
  function render() {
    const count = Math.ceil(data.predictions.length / pageSize);
    list.replaceChildren(...data.predictions.slice(index * pageSize, (index + 1) * pageSize).map(item => {
      const row = document.createElement("tr");
      for (const value of [item.row, label(item.class), item.score.toFixed(3), item.alternatives.map(a => label(a.class)).join(", ")]) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      }
      return row;
    }));
    page.textContent = (index + 1) + " / " + count;
    back.disabled = index === 0;
    next.disabled = index >= count - 1;
    results.hidden = false;
  }
  file.addEventListener("change", () => {
    run.disabled = busy || !file.files.length;
    results.hidden = true;
    data = undefined;
    if (file.files.length) message(file.files[0].name + " selected.");
  });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    const selected = file.files[0];
    if (!selected || busy) return;
    busy = true;
    run.disabled = true;
    file.disabled = true;
    results.hidden = true;
    message("Analyzing your uploaded readings…");
    try {
      const response = await fetch("/api/v1/classify", {
        method: "POST", headers: { "Content-Type": "text/csv" }, body: selected,
      });
      const result = await response.json();
      if (!response.ok) throw Error(result.detail || "The upload could not be analyzed.");
      data = result;
      index = 0;
      const summary = Object.entries(data.counts).map(([key, value]) => label(+key) + " " + value).join(", ");
      message("Analyzed " + data.samples + " uploaded rows. " + summary + ".");
      render();
    } catch (error) {
      message(error.message, true);
    } finally {
      busy = false;
      run.disabled = false;
      file.disabled = false;
    }
  });
  back.addEventListener("click", () => { index--; render(); });
  next.addEventListener("click", () => { index++; render(); });
  exportButton.addEventListener("click", () => {
    if (!data) return;
    const csv = ["row,predicted_class,model_score",
      ...data.predictions.map(row => [row.row, row.class, row.score].join(","))].join("\n") + "\n";
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "swtu-predictions.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  fetch("/api/v1/classify/model").then(response => response.ok ? response.json() : null).then(model => {
    if (!model) return;
    section.hidden = false;
    document.getElementById("classifier-benchmark").textContent =
      "Published holdout: " + model.test_rows.toLocaleString() + " rows. Accuracy " +
      (model.accuracy * 100).toFixed(1) + "%, macro F1 " + model.macro_f1.toFixed(3) + ".";
  }).catch(() => {});
})();
