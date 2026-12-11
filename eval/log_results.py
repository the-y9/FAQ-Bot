"""Log evaluation result files to MLflow and print a side-by-side comparison.

Usage:  python -m eval.log_results eval/results/python.json eval/results/browser.json
"""
import json
import os
import sys

from eval.tracking import log_result


def main(paths):
    results = [json.load(open(p, encoding="utf-8")) for p in paths]
    for r in results:
        run_id = log_result(r)
        print(f"Logged {r['name']} -> MLflow run {run_id}")

    lines = ["## Python vs in-browser bot", "",
             "| Metric | " + " | ".join(r["name"] for r in results) + " |",
             "|---|" + "---|" * len(results)]
    labels = {"top1": "Top-1 accuracy (in-scope)", "answered_right": "In-scope answered correctly",
              "fallback": "Out-of-scope refused", "overall": "Overall accuracy"}
    for key, label in labels.items():
        lines.append(f"| {label} | " + " | ".join(f"{r['metrics'][key]:.1%}" for r in results) + " |")
    lines.append("| Mean latency per question | " + " | ".join(f"{r['metrics']['latency_ms']:.1f} ms" for r in results) + " |")
    lines.append("| Model | " + " | ".join(f"{r['params']['model']} ({r['params']['dtype']})" for r in results) + " |")
    lines += ["", "Download the **mlflow-tracking** artifact below, unzip it, then run "
              "`mlflow ui --backend-store-uri sqlite:///mlflow.db` in that folder to browse the runs."]
    report = "\n".join(lines)
    print(report)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
