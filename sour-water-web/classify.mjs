const uploadLimit = 512 * 1024;
const maxInputRows = 1000;
const maxColumns = 27;
const numberText = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

class UploadError extends Error {
  constructor(message, status = 422) { super(message); this.status = status; }
}

async function readUpload(request) {
  if (request.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase() !== "text/csv") {
    throw new UploadError("Send a text/csv file.", 415);
  }
  const reader = request.body?.getReader();
  if (!reader) throw new UploadError("Choose a non-empty CSV file.");
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let bytes = 0;
  let source = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      bytes += value.byteLength;
      if (bytes > uploadLimit) {
        await reader.cancel();
        throw new UploadError("The CSV exceeds 512 KiB.", 413);
      }
      source += decoder.decode(value, { stream: true });
    }
    return source + decoder.decode();
  } catch (error) {
    if (error instanceof UploadError) throw error;
    throw new UploadError("The upload must be a readable UTF-8 CSV.");
  } finally {
    reader.releaseLock();
  }
}

function csvRows(source) {
  const rows = [];
  let row = [];
  let field = "";
  let state = "start";
  const text = source.replace(/^\uFEFF/, "");
  function pushField() {
    row.push(field.trim());
    if (row.length > maxColumns) throw new UploadError("The file has too many columns.");
    field = "";
    state = "start";
  }
  function pushRow() {
    pushField();
    if (row.some(value => value !== "") || row.length > 1) rows.push(row);
    row = [];
    if (rows.length > maxInputRows + 1) throw new UploadError("Use at most 1,000 data rows.", 413);
  }
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (state === "quoted") {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (ch === '"') state = "closed";
      else field += ch;
    } else if (ch === ",") pushField();
    else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      pushRow();
    } else if (ch === '"' && state === "start") state = "quoted";
    else if (ch === '"' || state === "closed") throw new UploadError("Invalid CSV quoting.");
    else { field += ch; state = "unquoted"; }
    if (field.length > 150) throw new UploadError("A CSV field exceeds 150 characters.");
  }
  if (state === "quoted") throw new UploadError("A quoted CSV field is incomplete.");
  if (field || row.length || state === "closed") pushRow();
  return rows;
}

function inputRecords(source, features) {
  const [header, ...data] = csvRows(source);
  if (!header || !data.length) throw new UploadError("Include a header and at least one data row.");
  const indices = features.map(name => header.indexOf(name));
  const featuresSet = new Set(features);
  const firstMissing = indices.indexOf(-1);
  if (firstMissing >= 0) throw new UploadError("Missing required column " + features[firstMissing] + ".");
  if (new Set(header).size !== header.length || header.some(name => name !== "CLASS" && !featuresSet.has(name))) {
    throw new UploadError("The header contains an unexpected or duplicate column.");
  }
  return data.map((row, index) => {
    if (row.length !== header.length) throw new UploadError("Data row " + (index + 1) + " has the wrong number of columns.");
    return indices.map((column, feature) => {
      const raw = row[column];
      const value = Math.fround(Number(raw));
      if (!numberText.test(raw) || !Number.isFinite(value)) {
        throw new UploadError("Data row " + (index + 1) + " needs a number in " + features[feature] + ".");
      }
      return value;
    });
  });
}

function predict(input, model) {
  const scores = new Array(model.labels.length).fill(0);
  for (const tree of model.trees) {
    let node = tree[0];
    while (node.length === 4) {
      const [feature, threshold, left, right] = node;
      node = tree[input[feature] <= threshold ? left : right];
    }
    for (let c = 0; c < scores.length; c++) scores[c] += node[c] / model.trees.length;
  }
  const ordered = scores.map((score, i) => ({ class: model.labels[i], score })).sort((a,b) => b.score - a.score || a.class - b.class);
  return { class: ordered[0].class, score: Number(ordered[0].score.toFixed(4)),
    alternatives: ordered.slice(1, 3).map(x => ({ class: x.class, score: Number(x.score.toFixed(4)) })) };
}

async function classifyUpload(request, model) {
  if (!model) throw new UploadError("The external classifier has not been deployed.", 503);
  const inputs = inputRecords(await readUpload(request), model.columns);
  const counts = {};
  const predictions = inputs.map((input, index) => {
    const best = predict(input, model);
    counts[best.class] = (counts[best.class] || 0) + 1;
    return { row: index + 1, ...best };
  });
  return { samples: inputs.length, dataset_kind: model.benchmark.dataset_kind,
    model_version: model.benchmark.commit, counts, predictions };
}
