const { html, css, client, uploadClient, trained, sample, model, evaluation, rows, version } = baked;
const profile = model.profile;
const groups = new Map(model.baselines.map(group => [JSON.stringify([group.unit, group.mode]), group]));

const across = (a, b) => a.reduce((sum, x, index) => sum + x * b[index], 0);
const mean = (values, column) => values.reduce((sum, row) => sum + row[column], 0) / values.length;
const rounded = (value, digits) => Number(value.toFixed(digits));

function match(z, signatures) {
  const compared = signatures.map(({ label, center, radius }) => ({
    label, radius, distance: Math.sqrt(z.reduce((sum, value, i) => sum + (value - center[i]) ** 2, 0) / z.length),
  })).sort((a, b) => a.distance - b.distance || a.label.localeCompare(b.label, "en"));
  const best = compared[0];
  const second = compared[1];
  const margin = second ? (second.distance - best.distance) / (second.distance + 1e-10) : 1;
  return {
    diagnosis: best && best.distance <= best.radius && margin >= profile.diagnosis_margin ? best.label : "unknown",
    candidates: compared.slice(0, 3).map(({ label, distance, radius }) => ({
      label, distance: rounded(distance, 5), within_profile: distance <= radius,
    })),
  };
}

function replay() {
  const histories = new Map();
  const counts = {};
  const result = rows.map(({ timestamp, unit, mode, episode, values }) => {
    if (!histories.has(unit)) histories.set(unit, { history: [], prior: null, flat: [], high: 0, low: 0, active: false });
    const state = histories.get(unit);
    const group = groups.get(JSON.stringify([unit, mode]));
    const time = Date.parse(timestamp);
    const prior = state.prior;
    const discontinuity = prior && (prior.mode !== mode || prior.episode !== episode ||
      Math.abs((time - prior.time) / 1000 - profile.cadence_seconds) > profile.cadence_tolerance_seconds);
    const quality = profile.tags.flatMap((tag, i) => {
      const value = values[i];
      if (value == null) return [tag.name + ":missing"];
      if (!Number.isFinite(value) || Math.abs(value) > 1e12) return [tag.name + ":invalid"];
      if ((tag.minimum !== null && value < tag.minimum) || (tag.maximum !== null && value > tag.maximum)) {
        return [tag.name + ":outside_input_range"];
      }
      return [];
    });
    state.prior = { mode, episode, time, values, valid: !quality.length };
    if (discontinuity || quality.length) {
      state.history = [];
      state.flat = [];
    }
    let reason = quality.join(", ") || null;
    if (!reason) {
      state.flat = values.map((value, i) => prior?.valid && !discontinuity && value === prior.values[i]
        ? (state.flat[i] || 1) + 1 : 1);
      const stale = profile.tags.filter((tag, i) => tag.flatline !== null && state.flat[i] >= tag.flatline);
      if (stale.length) {
        state.history = [];
        reason = "flatline: " + stale.map(tag => tag.name).join(", ");
      } else {
        state.history.push(values);
        if (state.history.length > profile.window) state.history.shift();
        if (state.history.length < profile.window) reason = discontinuity ? "cadence_or_mode_change" : "window_warmup";
      }
    }
    if (!group) reason = "unsupported_unit_or_mode" + (reason ? "; " + reason : "");
    const sample = { timestamp, unit, mode, episode, status: "unscored", reason, score: null,
      threshold: null, diagnosis: null, evidence: [], candidates: [] };
    if (reason) {
      Object.assign(state, { high: 0, low: 0, active: false });
    } else {
      const cols = profile.tags.length;
      const window = state.history;
      const third = Math.max(1, Math.floor(profile.window / 3));
      const level = profile.tags.map((_, i) => mean(window, i));
      const change = profile.tags.map((_, i) => mean(window.slice(-third), i) - mean(window.slice(0, third), i));
      const z = [...level, ...change].map((value, i) => (value - group.center[i]) / group.scale[i]);
      const score = Math.max(0, across(z, group.precision.map(weights => across(weights, z))));
      const breached = score > group.threshold;
      state.high = breached ? state.high + 1 : 0;
      state.low = breached ? 0 : state.low + 1;
      state.active = (state.active || state.high >= profile.persistence) && state.low < profile.recovery;
      Object.assign(sample, { score, threshold: group.threshold,
        status: state.active ? "alert" : breached ? "watch" : "within_baseline",
        reason: state.active && !breached ? "recovering" : null });
      if (state.active || breached) {
        sample.evidence = z.map((value, i) => ({ value, i })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
          .slice(0, 4).map(({ i, value }) => ({
            tag: profile.tags[i % cols].name, feature: i < cols ? "window_mean" : "window_change",
            deviation: rounded(value, 4),
          }));
      }
      if (state.active) Object.assign(sample, breached ? match(z, group.signatures) : { diagnosis: "unknown" });
    }
    counts[sample.status] = (counts[sample.status] || 0) + 1;
    return sample;
  });
  return { model_source: model.source, model_version: version, counts, rows: result };
}

const headers = {
  "Cache-Control": "no-store",
  "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'",
  "Referrer-Policy": "no-referrer",
  "X-Content-Type-Options": "nosniff",
};

function json(value, status = 200) {
  return Response.json(value, { headers, status });
}

export default {
  async fetch(request) {
    const path = new URL(request.url).pathname;
    if (request.method === "POST" && path === "/api/v1/classify") {
      try {
        return json(await classifyUpload(request, trained));
      } catch (error) {
        if (!(error instanceof UploadError)) throw error;
        return json({ detail: error.message }, error.status);
      }
    }
    if (request.method !== "GET") {
      return json({ detail: "This public demo accepts only the included synthetic telemetry." }, 405);
    }
    const page = {
      "/": [html, "text/html; charset=utf-8"],
      "/static/style.css": [css, "text/css; charset=utf-8"],
      "/static/client.js": [client, "text/javascript; charset=utf-8"],
      "/static/upload.js": [uploadClient, "text/javascript; charset=utf-8"],
      "/api/v1/classify/sample": [sample, "text/csv; charset=utf-8"],
    }[path];
    if (Array.isArray(page)) return new Response(page[0], { headers: { ...headers, "Content-Type": page[1] } });
    if (path === "/api/v1/classify/model") return trained ? json(trained.benchmark) : json({ detail: "Classifier unavailable." }, 503);
    if (path === "/healthz") return json({ status: "ready" });
    if (path === "/api/v1/demo") return json(replay());
    if (path === "/api/v1/demo/evaluation") return json(evaluation);
    if (path === "/api/v1/model") return json({
      source: model.source, version, profile, bundled_demo: true, operationally_validated: false, notes: model.notes,
      groups: model.baselines.map(group => ({
        unit: group.unit, mode: group.mode, training_windows: group.train_windows,
        calibration_windows: group.calibration_windows, fault_labels: group.signatures.map(signature => signature.label),
      })),
    });
    return json({ detail: "Not found" }, 404);
  },
};
