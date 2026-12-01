"""Offline evaluation for FAQ-Bot.

Measures, on a hand-written set of paraphrased and out-of-scope questions:
  * top-1 accuracy   - in-scope questions matched to the right FAQ
  * fallback rate    - out-of-scope questions correctly refused (score below threshold)
  * overall accuracy - both together, swept over similarity thresholds

Run from the repo root:  python -m eval.evaluate  [--threshold 0.3] [--min-accuracy 0.0]
The model is downloaded from Hugging Face on first run.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from sentence_transformers import util

from v2.faq_bot import THRESHOLD
from v2.faq_data import faq_data, model

EVAL_PATH = Path(__file__).with_name("eval_set.jsonl")


def load_eval_set():
    with EVAL_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_all(questions):
    """Return (best_index, best_score) for every question, plus mean latency in ms."""
    faq_emb = torch.stack([faq["embedding"] for faq in faq_data])
    start = time.perf_counter()
    q_emb = model.encode(questions, convert_to_tensor=True)
    elapsed = time.perf_counter() - start
    sims = util.cos_sim(q_emb, faq_emb)
    scores, idx = sims.max(dim=1)
    return idx.tolist(), scores.tolist(), 1000 * elapsed / len(questions)


def metrics(rows, preds, scores, threshold):
    in_scope = [(r, p, s) for r, p, s in zip(rows, preds, scores) if r["expected"] is not None]
    oos = [(r, p, s) for r, p, s in zip(rows, preds, scores) if r["expected"] is None]
    top1 = sum(p == r["expected"] for r, p, _ in in_scope) / len(in_scope)
    answered_right = sum(p == r["expected"] and s >= threshold for r, p, s in in_scope) / len(in_scope)
    refused = sum(s < threshold for _, _, s in oos) / len(oos) if oos else 1.0
    overall = (answered_right * len(in_scope) + refused * len(oos)) / len(rows)
    return {"top1": top1, "answered_right": answered_right, "fallback": refused, "overall": overall}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--min-accuracy", type=float, default=0.0,
                    help="Exit non-zero if overall accuracy at --threshold falls below this (regression gate).")
    args = ap.parse_args()

    rows = load_eval_set()
    preds, scores, latency_ms = score_all([r["question"] for r in rows])
    m = metrics(rows, preds, scores, args.threshold)

    lines = [
        "## FAQ-Bot evaluation",
        f"Eval set: {sum(r['expected'] is not None for r in rows)} paraphrased questions, "
        f"{sum(r['expected'] is None for r in rows)} out-of-scope questions. Model: all-MiniLM-L6-v2.",
        "",
        f"| Metric (threshold {args.threshold}) | Value |",
        "|---|---|",
        f"| Top-1 accuracy (in-scope, ignoring threshold) | {m['top1']:.1%} |",
        f"| In-scope answered correctly | {m['answered_right']:.1%} |",
        f"| Out-of-scope correctly refused | {m['fallback']:.1%} |",
        f"| Overall accuracy | {m['overall']:.1%} |",
        f"| Mean encode latency per question (batched, CPU) | {latency_ms:.1f} ms |",
        "",
        "| Threshold | In-scope answered correctly | Out-of-scope refused | Overall |",
        "|---|---|---|---|",
    ]
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        s = metrics(rows, preds, scores, t)
        lines.append(f"| {t} | {s['answered_right']:.1%} | {s['fallback']:.1%} | {s['overall']:.1%} |")

    misses = [(r["question"], r["expected"], p, sc) for r, p, sc in zip(rows, preds, scores)
              if (r["expected"] is not None and (p != r["expected"] or sc < args.threshold))
              or (r["expected"] is None and sc >= args.threshold)]
    if misses:
        lines += ["", "### Errors", "| Question | Expected | Got | Score |", "|---|---|---|---|"]
        for q, e, p, sc in misses:
            exp = faq_data[e]["q"] if e is not None else "(refuse)"
            lines.append(f"| {q} | {exp} | {faq_data[p]['q']} | {sc:.2f} |")

    report = "\n".join(lines)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report + "\n")

    if m["overall"] < args.min_accuracy:
        print(f"\nFAIL: overall accuracy {m['overall']:.1%} < required {args.min_accuracy:.1%}")
        sys.exit(1)


if __name__ == "__main__":
    main()
