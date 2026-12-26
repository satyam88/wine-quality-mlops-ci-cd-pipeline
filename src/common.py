# Shared by all pipeline stages: file names, MLflow connection and the run summary
import json
import os

CLEAN = "data/clean.csv"                 # stage 2: preprocess.py
FEATURES = "data/features.csv"           # stage 3: features.py
TRAIN, VALIDATION, TEST = "data/train.csv", "data/validation.csv", "data/test.csv"   # stage 4: split.py
CANDIDATES = "data/candidates.json"      # stage 5: train.py      (the MLflow runs of this pipeline)
BEST = "data/best.json"                  # stage 6: evaluate.py   (the best of them)

EXPERIMENT = "wine_quality"
MODEL_NAME = "wine-quality-model"

# The 11 measurements a client sends to the live model
RAW_FEATURES = ["fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar", "chlorides",
                "free_sulfur_dioxide", "total_sulfur_dioxide", "density", "pH", "sulphates", "alcohol"]


def connect():
    """Use the MLflow server (in the pipeline: the tunnel to EKS)."""
    import mlflow                        # only here: the data stages do not need MLflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT)


def save_json(path, value):
    with open(path, "w") as f:
        json.dump(value, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def summary(text):
    """Print a result, and show it on the summary page of the GitHub Actions run."""
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n\n")
