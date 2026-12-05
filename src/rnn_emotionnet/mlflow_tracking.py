"""Small helper for recording a trained model in MLflow."""

from pathlib import Path
from typing import Any

import mlflow
from sklearn.metrics import accuracy_score, f1_score


TRACKING_DIR = Path(__file__).resolve().parents[2] / "mlruns"


def log_training_run(
    *,
    model_name: str,
    params: dict[str, Any],
    history: Any,
    y_true: Any,
    y_pred: Any,
    model_path: str | Path,
) -> str:
    TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_DIR.as_uri())
    mlflow.set_experiment("emotionnet-training")

    metrics: dict[str, float] = {
        "val_accuracy": float(accuracy_score(y_true, y_pred)),
        "val_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    val_loss = history.history.get("val_loss", [])
    if val_loss:
        metrics["val_loss"] = float(val_loss[-1])

    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_param("epochs_completed", len(history.epoch))
        model_file = Path(model_path)
        if model_file.is_file():
            mlflow.log_artifact(str(model_file), artifact_path="model")

    print(f"MLflow run {model_name}: {run.info.run_id} — {metrics}")
    return run.info.run_id
