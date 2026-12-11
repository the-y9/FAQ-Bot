// Evaluates the in-browser bot (frontend/bot.js) with the same quantized model visitors download.
// Run from the repo root:  npm ci && node eval/evaluate_browser.mjs [--threshold 0.3] [--min-accuracy 0.7]
import { readFileSync, appendFileSync } from "node:fs";
import { pipeline } from "@huggingface/transformers";
import { createBot, MODEL_ID, MODEL_DTYPE, THRESHOLD } from "../frontend/bot.js";

const arg = (name, def) => {
  const i = process.argv.indexOf(name);
  return i > -1 ? Number(process.argv[i + 1]) : def;
};
const threshold = arg("--threshold", THRESHOLD);
const minAccuracy = arg("--min-accuracy", 0);

const faqs = JSON.parse(readFileSync(new URL("../frontend/faq_data.json", import.meta.url), "utf-8"));
const rows = readFileSync(new URL("./eval_set.jsonl", import.meta.url), "utf-8")
  .split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));

const extractor = await pipeline("feature-extraction", MODEL_ID, { dtype: MODEL_DTYPE });
const bot = await createBot(extractor, faqs, threshold);

const start = performance.now();
const results = [];
for (const r of rows) results.push(await bot.scoreMany([r.question])); // one at a time, like a visitor
const latencyMs = (performance.now() - start) / rows.length;
const preds = results.map(([x]) => x);

function metrics(t) {
  const inScope = rows.map((r, i) => [r, preds[i]]).filter(([r]) => r.expected !== null);
  const oos = rows.map((r, i) => [r, preds[i]]).filter(([r]) => r.expected === null);
  const top1 = inScope.filter(([r, p]) => p.index === r.expected).length / inScope.length;
  const right = inScope.filter(([r, p]) => p.index === r.expected && p.score >= t).length / inScope.length;
  const refused = oos.length ? oos.filter(([, p]) => p.score < t).length / oos.length : 1;
  const overall = (right * inScope.length + refused * oos.length) / rows.length;
  return { top1, right, refused, overall };
}
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const m = metrics(threshold);
const nIn = rows.filter((r) => r.expected !== null).length;

const lines = [
  "## FAQ-Bot evaluation — in-browser model (Transformers.js)",
  `Eval set: ${nIn} paraphrased questions, ${rows.length - nIn} out-of-scope questions. Model: ${MODEL_ID} (${MODEL_DTYPE}).`,
  "",
  `| Metric (threshold ${threshold}) | Value |`,
  "|---|---|",
  `| Top-1 accuracy (in-scope, ignoring threshold) | ${pct(m.top1)} |`,
  `| In-scope answered correctly | ${pct(m.right)} |`,
  `| Out-of-scope correctly refused | ${pct(m.refused)} |`,
  `| Overall accuracy | ${pct(m.overall)} |`,
  `| Mean latency per question (one at a time, CPU) | ${latencyMs.toFixed(1)} ms |`,
  "",
  "| Threshold | In-scope answered correctly | Out-of-scope refused | Overall |",
  "|---|---|---|---|",
  ...[0.2, 0.3, 0.4, 0.5, 0.6, 0.7].map((t) => {
    const s = metrics(t);
    return `| ${t} | ${pct(s.right)} | ${pct(s.refused)} | ${pct(s.overall)} |`;
  }),
];
const misses = rows.map((r, i) => [r, preds[i]]).filter(([r, p]) =>
  r.expected !== null ? p.index !== r.expected || p.score < threshold : p.score >= threshold);
if (misses.length) {
  lines.push("", "### Errors", "| Question | Expected | Got | Score |", "|---|---|---|---|");
  for (const [r, p] of misses)
    lines.push(`| ${r.question} | ${r.expected !== null ? faqs[r.expected].q : "(refuse)"} | ${faqs[p.index].q} | ${p.score.toFixed(2)} |`);
}
const report = lines.join("\n");
console.log(report);
if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, report + "\n");

if (m.overall < minAccuracy) {
  console.log(`\nFAIL: overall accuracy ${pct(m.overall)} < required ${pct(minAccuracy)}`);
  process.exit(1);
}
