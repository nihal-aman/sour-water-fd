import { readFile, mkdir, copyFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";

const read = (name) => readFile(new URL(name, import.meta.url), "utf8");
const [html, css, client, rawModel, rawEvaluation, rawDemo, worker, uploadClient, classifier, sample, classifierModule] = await Promise.all(
  ["public/index.html", "public/style.css", "public/client.js", "data/model.json",
   "data/evaluation.json", "data/demo.csv", "worker.mjs", "public/upload.js",
   "data/swtu-classifier.json", "data/swtu-sample.csv", "classify.mjs"].map(name =>
    name === "data/swtu-classifier.json" ? read(name).catch(error => {
      if (error.code !== "ENOENT") throw error;
      return "null";
    }) : read(name)),
);
const model = JSON.parse(rawModel);
const evaluation = JSON.parse(rawEvaluation);
if (model.source !== "synthetic" || evaluation.source !== "synthetic") {
  throw Error("The web build accepts only bundled synthetic artifacts.");
}
const [header, ...lines] = rawDemo.trimEnd().split("\n");
const names = header.split(",");
const rows = lines.map(line => {
  const input = Object.fromEntries(line.split(",").map((value, index) => [names[index], value]));
  if (input.unit !== "SWS-DEMO" || !input.episode.startsWith("demo-")) throw Error("Unexpected demo telemetry.");
  return {
    timestamp: input.timestamp, unit: input.unit, mode: input.mode, episode: input.episode,
    values: model.profile.tags.map(tag => input[tag.name] === "" ? null : Number(input[tag.name])),
  };
});
const trained = JSON.parse(classifier);
if (trained && (trained.format !== 1 || trained.columns.length !== 26 || !trained.trees.length
  || trained.benchmark.source !== "https://github.com/nogueira-ju/SWTU_FDD")) {
  throw Error("Invalid SWTU classifier artifact.");
}
const baked = {
  html, css, client, uploadClient, trained, sample, model, evaluation, rows,
  version: createHash("sha256").update(rawModel).digest("hex"),
};
await mkdir(new URL("dist/server/", import.meta.url), { recursive: true });
await mkdir(new URL("dist/.openai/", import.meta.url), { recursive: true });
await copyFile(new URL(".openai/hosting.json", import.meta.url), new URL("dist/.openai/hosting.json", import.meta.url));
await writeFile(new URL("dist/server/index.js", import.meta.url),
  "const baked = " + JSON.stringify(baked) + ";\n" + classifierModule + "\n" + worker);
