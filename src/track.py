"""Experiment tracking with MLflow, stored on this computer.

Runs go to `mlflow.db` and `mlartifacts/` in the project folder (both ignored by git).
Look at them with:  .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db

Rule for this project: the 2022 test year is not used to choose settings. A run records
which settings were used and how they scored, as evidence of how the model was chosen.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # no anonymous usage data

import mlflow  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = "stage1-later-cohort"


def _setup() -> None:
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def log_run(name: str, params: dict, metrics: dict, artifacts: list[Path], tags: dict | None = None,
            model=None) -> None:
    _setup()
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("git_commit", _commit())
        for key, value in (tags or {}).items():
            mlflow.set_tag(key, value)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for path in artifacts:
            mlflow.log_artifact(str(path))
        if model is not None:
            mlflow.lightgbm.log_model(model, name="model")


def log_explanations(report: Path, figure: Path, importance: dict) -> None:
    log_run("explanations", {}, {f"importance_{k}": float(v) for k, v in importance.items()},
            [report, figure], tags={"stage": "2a explanations"})
