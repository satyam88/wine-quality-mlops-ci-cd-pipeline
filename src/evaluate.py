# Stage 6: evaluation. Score every trained model on the validation wines and pick the best.
#     python src/evaluate.py        -> data/best.json
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from common import BEST, CANDIDATES, RAW_FEATURES, VALIDATION, connect, load_json, save_json, summary
from data import TARGET


def score(model, X, y):
    predicted = model.predict(X)
    return {
        "roc_auc": float(roc_auc_score(y, model.predict_proba(X)[:, 1])),     # 0.5 = guessing, 1.0 = perfect
        "f1": float(f1_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),   # called good: how many really are
        "recall": float(recall_score(y, predicted)),                          # really good: how many we found
    }


def main():
    connect()
    client = MlflowClient()
    df = pd.read_csv(VALIDATION)
    results = []
    for c in load_json(CANDIDATES):
        model = mlflow.sklearn.load_model(f"models:/{c['model_id']}")
        metrics = score(model, df[RAW_FEATURES], df[TARGET])
        for name, value in metrics.items():
            client.log_metric(c["run_id"], f"val_{name}", value)
        results.append({**c, **metrics})
    results.sort(key=lambda r: r["roc_auc"], reverse=True)
    save_json(BEST, results[0])
    rows = "\n".join(f"| {r['name']} | {r['roc_auc']:.3f} | {r['f1']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} |" for r in results)
    summary(f"### Evaluation on {len(df)} validation wines\n\n| Run | ROC AUC | F1 | Precision | Recall |\n|---|---|---|---|---|\n{rows}\n\n"
            f"Best candidate: **{results[0]['name']}**")


if __name__ == "__main__":
    main()
