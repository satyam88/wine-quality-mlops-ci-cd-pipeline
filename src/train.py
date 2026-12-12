# Train the wine quality model, log every run to MLflow, check the quality gate,
# and register + promote the best model if it beats the current @champion.
#     python src/train.py
import os
import warnings

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from data import download, load_split, set_output

EXPERIMENT = "wine_quality"
MODEL_NAME = "wine-quality-model"
MIN_AUC = 0.80           # quality gate: a weaker model is never registered

# MLflow warns that the 0/1 predictions are integers: expected for a classifier
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")

# The settings to try: one MLflow run each
PARAMS = [
    {"n_estimators": 100, "max_depth": 4},
    {"n_estimators": 100, "max_depth": 8},
    {"n_estimators": 200, "max_depth": 4},
    {"n_estimators": 200, "max_depth": 8},
]


def train(params, X_train, y_train):
    # class_weight="balanced": good wines are rare (14%), so they count more
    model = RandomForestClassifier(**params, class_weight="balanced", random_state=42, n_jobs=-1)
    return model.fit(X_train, y_train)


def evaluate(model, X_test, y_test):
    return {
        "roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        "f1": f1_score(y_test, model.predict(X_test)),
        "accuracy": accuracy_score(y_test, model.predict(X_test)),
    }


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()

    download()
    X_train, X_test, y_train, y_test = load_split()

    # ---- 1. Train and log one run per setting; remember the best ----
    best = None
    for params in PARAMS:
        name = f"rf_n{params['n_estimators']}_d{params['max_depth']}"
        with mlflow.start_run(run_name=name):
            model = train(params, X_train, y_train)
            metrics = evaluate(model, X_test, y_test)
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tag("git_commit", os.getenv("GITHUB_SHA", "local")[:7])
            info = mlflow.sklearn.log_model(
                model, name="model", input_example=X_train.head(3),
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )
        print(f"{name:<12} ROC AUC={metrics['roc_auc']:.3f}  F1={metrics['f1']:.3f}  accuracy={metrics['accuracy']:.3f}")
        if best is None or metrics["roc_auc"] > best["roc_auc"]:
            best = {"name": name, "roc_auc": metrics["roc_auc"], "model_id": info.model_id}
    print(f"Best run: {best['name']} (ROC AUC {best['roc_auc']:.3f})")

    # ---- 2. Quality gate ----
    if best["roc_auc"] < MIN_AUC:
        raise SystemExit(f"Quality gate failed: ROC AUC {best['roc_auc']:.3f} < {MIN_AUC}")
    print(f"Quality gate passed: ROC AUC {best['roc_auc']:.3f} >= {MIN_AUC}")

    # ---- 3. Compare with the current champion (same test data) ----
    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
        champion_auc = client.get_run(champion.run_id).data.metrics["roc_auc"]
    except MlflowException:
        champion, champion_auc = None, None      # first run: no champion yet
    if champion and best["roc_auc"] <= champion_auc:
        print(f"Kept the champion: version {champion.version} has ROC AUC {champion_auc:.3f}")
        set_output("promoted", "false")
        return

    # ---- 4. Register the new model and make it the champion ----
    version = mlflow.register_model(f"models:/{best['model_id']}", MODEL_NAME).version
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    if champion:
        client.set_registered_model_alias(MODEL_NAME, "previous", champion.version)
    print(f"Registered {MODEL_NAME} version {version} and promoted it to @champion")
    set_output("promoted", "true")
    set_output("model_version", version)


if __name__ == "__main__":
    main()
