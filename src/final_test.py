# Stage 7: model testing. One final test of the best candidate on wines no stage has used before.
# A failed check stops the pipeline: the model is never registered.
#     python src/final_test.py
import time

import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from common import BEST, RAW_FEATURES, TEST, connect, load_json, summary
from data import TARGET
from evaluate import score

MIN_AUC = 0.80           # quality gate: a weaker model is never registered


def run_checks(model, X, y):
    """Return (name, passed, detail) for every check."""
    metrics = score(model, X, y)
    weak, strong = X.assign(alcohol=9.0), X.assign(alcohol=13.0)
    good = lambda data: model.predict_proba(data)[:, 1].mean()
    start = time.perf_counter()
    predictions = model.predict(X)
    seconds = time.perf_counter() - start
    return metrics, [
        ("Quality gate", metrics["roc_auc"] >= MIN_AUC, f"ROC AUC {metrics['roc_auc']:.3f}, at least {MIN_AUC}"),
        ("One answer per wine, 0 or 1", len(predictions) == len(X) and set(predictions) <= {0, 1}, f"{len(predictions)} answers"),
        ("More alcohol looks better", good(strong) > good(weak), f"{good(weak):.2f} at 9%, {good(strong):.2f} at 13%"),
        ("Fast enough", seconds < 1.0, f"{len(X)} wines in {seconds:.2f} s"),
    ]


def main():
    connect()
    best = load_json(BEST)
    df = pd.read_csv(TEST)
    model = mlflow.sklearn.load_model(f"models:/{best['model_id']}")
    metrics, checks = run_checks(model, df[RAW_FEATURES], df[TARGET])
    for name, value in metrics.items():
        MlflowClient().log_metric(best["run_id"], f"test_{name}", value)
    rows = "\n".join(f"| {name} | {'passed' if ok else 'FAILED'} | {detail} |" for name, ok, detail in checks)
    summary(f"### Model testing: {best['name']} on {len(df)} unseen wines\n\n| Check | Result | Detail |\n|---|---|---|\n{rows}")
    if not all(ok for _, ok, _ in checks):
        raise SystemExit("Model testing failed: the model is not registered")


if __name__ == "__main__":
    main()
