# Stage 8: select the best model. The candidate must beat the live @champion on the same test wines;
# only then it is registered in MLflow, and only then the pipeline builds an image and deploys it.
#     python src/select_model.py
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from common import BEST, MODEL_NAME, RAW_FEATURES, TEST, connect, load_json, summary
from data import TARGET, set_output
from evaluate import score


def main():
    connect()
    client = MlflowClient()
    best = load_json(BEST)
    df = pd.read_csv(TEST)
    auc = lambda uri: score(mlflow.sklearn.load_model(uri), df[RAW_FEATURES], df[TARGET])["roc_auc"]

    new_auc = auc(f"models:/{best['model_id']}")
    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        champion = None                          # first run: no champion yet
    old_auc = auc(f"models:/{MODEL_NAME}/{champion.version}") if champion else None
    table = (f"### Select the best model\n\n| Model | ROC AUC on the test wines |\n|---|---|\n| {best['name']} (new) | {new_auc:.3f} |\n"
             + (f"| version {champion.version} (@champion) | {old_auc:.3f} |" if champion else "| no champion yet | - |"))

    if champion and new_auc <= old_auc:
        summary(f"{table}\n\nKept the champion: version {champion.version}. Nothing to deploy.")
        set_output("promoted", "false")
        return

    version = mlflow.register_model(f"models:/{best['model_id']}", MODEL_NAME).version
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    if champion:
        client.set_registered_model_alias(MODEL_NAME, "previous", champion.version)
    summary(f"{table}\n\nRegistered {MODEL_NAME} version {version} and promoted it to @champion")
    set_output("promoted", "true")
    set_output("model_version", version)


if __name__ == "__main__":
    main()
