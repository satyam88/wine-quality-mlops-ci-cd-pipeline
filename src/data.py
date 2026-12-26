# Download the Red Wine Quality data from Kaggle and prepare it for training
import io
import json
import os
import zipfile

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

URL = "https://www.kaggle.com/api/v1/datasets/download/uciml/red-wine-quality-cortez-et-al-2009"
RAW = "data/winequality-red.csv"
TARGET = "good"          # 1 = good wine (quality 7 or higher), 0 = not


def download(path=RAW):
    """Download and unzip the dataset once (no Kaggle account needed)."""
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Kaggle refuses Python's default user agent, so send the one curl uses
    response = requests.get(URL, headers={"User-Agent": "curl/8.7.1"}, timeout=60)
    response.raise_for_status()
    zipfile.ZipFile(io.BytesIO(response.content)).extract(os.path.basename(path), os.path.dirname(path))


def prepare(df):
    """Remove duplicates, use names without spaces, turn quality into good = 0/1."""
    df = df.drop_duplicates().copy()
    df.columns = [c.replace(" ", "_") for c in df.columns]
    df[TARGET] = (df["quality"] >= 7).astype(int)
    return df.drop(columns=["quality"])


def load_split(path=RAW):
    """80% to train, 20% to test; stratify keeps the share of good wines equal."""
    df = prepare(pd.read_csv(path))
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def set_output(name, value):
    """Pass a value on: to later GitHub Actions steps, or to Airflow (does nothing on a laptop)."""
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"{name}={value}\n")
    if os.path.isdir("/airflow/xcom"):           # a pod of Airflow: the file becomes the task's XCom
        path, values = "/airflow/xcom/return.json", {}
        if os.path.exists(path):
            with open(path) as f:
                values = json.load(f)
        with open(path, "w") as f:
            json.dump({**values, name: value}, f)


if __name__ == "__main__":
    download()
    X_train, X_test, y_train, y_test = load_split()
    print("Train:", X_train.shape, " Test:", X_test.shape, f" Good wines: {y_train.mean():.1%}")
