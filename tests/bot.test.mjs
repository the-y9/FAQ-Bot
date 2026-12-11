// Unit tests for frontend/bot.js with a stand-in model (no download). Run: node --test tests/bot.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createBot, FALLBACK, THRESHOLD } from "../frontend/bot.js";

const faqs = JSON.parse(readFileSync(new URL("../frontend/faq_data.json", import.meta.url), "utf-8"));

// Stand-in embedding: normalized letter counts. Enough to test the matching logic.
const vec = (t) => {
  const v = Array(26).fill(0);
  for (const c of t.toLowerCase()) { const k = c.charCodeAt(0) - 97; if (k >= 0 && k < 26) v[k]++; }
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
};
const extractor = async (texts) => ({ tolist: () => texts.map(vec) });

test("every FAQ question returns its own answer", async () => {
  const bot = await createBot(extractor, faqs);
  for (const f of faqs) assert.equal((await bot.ask(f.q)).answer, f.a, f.q);
});

test("exact match scores 1 and returns both embeddings for the visualization", async () => {
  const r = await (await createBot(extractor, faqs)).ask("How do I reset my password?");
  assert.ok(Math.abs(r.score - 1) < 1e-9);
  assert.equal(r.matched_question, "How do I reset my password?");
  assert.equal(r.user_embedding.length, r.matched_embedding.length);
});

test("falls back below the threshold", async () => {
  const bot = await createBot(extractor, faqs, 1.01);
  assert.equal((await bot.ask("Hi")).answer, FALLBACK);
});

test("default threshold matches the Python bot", () => {
  const py = readFileSync(new URL("../v2/faq_bot.py", import.meta.url), "utf-8");
  assert.equal(Number(py.match(/^THRESHOLD = ([\d.]+)/m)[1]), THRESHOLD);
});
