"""Log FAQ-Bot evaluation results to MLflow.

Both evaluators (Python: eval/evaluate.py, browser: eval/evaluate_browser.mjs) write the same JSON shape:
  {"name", "params": {...}, "metrics": {...}, "sweep": [{threshold, answered_right, fallback, overall}],
   "errors": [{question, expected, got, score}], "report_md": "..."}
This module turns one such result into an MLflow run in the "faq-bot-eval" experiment.

Tracking URI: $MLFLOW_TRACKING_URI if set, otherwise a local SQLite file (sqlite:///mlflow.db).
View with:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import os
import subprocess

EXPERIMENT = "faq-bot-eval"


def _git_commit():
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _ci_run_url():
    server, repo, run = (os.environ.get(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
    return f"{server}/{repo}/actions/runs/{run}" if server and repo and run else None


def log_result(result: dict) -> str:
    """Log one evaluation result as an MLflow run and return the run id."""
    import mlflow  # imported here so the evaluators work without MLflow installed

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=result["name"]) as run:
        tags = {"bot": result["name"], "git_commit": _git_commit(),
                "source": "github-actions" if os.environ.get("GITHUB_ACTIONS") else "local"}
        if _ci_run_url():
            tags["ci_run_url"] = _ci_run_url()
        mlflow.set_tags(tags)
        mlflow.log_params(result["params"])
        mlflow.log_metrics(result["metrics"])
        # The threshold sweep as metric curves: step = threshold x 100 (20, 30, ... 70).
        for row in result["sweep"]:
            step = round(row["threshold"] * 100)
            mlflow.log_metrics({f"sweep_{k}": row[k] for k in ("answered_right", "fallback", "overall")}, step=step)
        mlflow.log_text(result["report_md"], "report.md")
        mlflow.log_dict({"errors": result["errors"]}, "errors.json")
        return run.info.run_id
