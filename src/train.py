# Stage 5: training. Train one model per setting and log each one as a run in MLflow.
#     python src/train.py        -> data/candidates.json
import os
import warnings

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from common import CANDIDATES, RAW_FEATURES, TRAIN, connect, save_json, summary
from data import TARGET
from features import add_features

# MLflow warns that the 0/1 predictions are integers: expected for a classifier
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")

# The settings to try: one MLflow run each
PARAMS = [
    {"n_estimators": 100, "max_depth": 8},
    {"n_estimators": 100, "max_depth": 12},
    {"n_estimators": 200, "max_depth": 8},
    {"n_estimators": 200, "max_depth": 12},
]


def build_model(params):
    """Feature engineering + random forest in one model: clients only send the 11 measurements."""
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        # class_weight="balanced": good wines are rare (14%), so they count more
        ("forest", RandomForestClassifier(**params, class_weight="balanced", random_state=42, n_jobs=-1)),
    ])


def main():
    connect()
    train = pd.read_csv(TRAIN)
    X, y = train[RAW_FEATURES], train[TARGET]
    candidates, lines = [], ["### Training", "", "| Run | Trees | Depth |", "|---|---|---|"]
    for params in PARAMS:
        name = f"rf_n{params['n_estimators']}_d{params['max_depth']}"
        with mlflow.start_run(run_name=name) as run:
            model = build_model(params).fit(X, y)
            mlflow.log_params(params)
            mlflow.set_tag("git_commit", os.getenv("GITHUB_SHA", "local")[:7])
            if os.path.exists("reports/eda.png"):
                mlflow.log_artifact("reports/eda.png")     # the charts of stage 1, next to the model
            info = mlflow.sklearn.log_model(
                model, name="model", input_example=X.head(3),
                code_paths=["src/features.py"],        # the model needs add_features() when it is served
                skops_trusted_types=["features.add_features", "sklearn.tree._tree.Tree"],
            )
        candidates.append({"name": name, "run_id": run.info.run_id, "model_id": info.model_id})
        lines.append(f"| {name} | {params['n_estimators']} | {params['max_depth']} |")
    save_json(CANDIDATES, candidates)
    summary("\n".join(lines) + f"\n\n{len(candidates)} models trained on {len(train)} wines and logged to MLflow")


if __name__ == "__main__":
    main()
