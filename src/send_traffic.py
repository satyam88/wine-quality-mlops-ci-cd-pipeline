# Send wines to the live model, like a wine shop app would, to create traffic for monitoring
#     python src/send_traffic.py            normal wines
#     python src/send_traffic.py --drift    only strong wines
import argparse

import pandas as pd
import requests

from data import RAW, TARGET, download, prepare

URL = "https://wine-quality.cloudcortex.in/invocations"     # the live model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=URL, help="the model's /invocations URL")
    parser.add_argument("--drift", action="store_true", help="send only wines with 12%% alcohol or more")
    args = parser.parse_args()

    download()
    wines = prepare(pd.read_csv(RAW)).drop(columns=[TARGET])
    if args.drift:
        # A new supplier: from now on the shop sells only strong wines
        wines = wines[wines["alcohol"] >= 12]
    rows = wines.sample(200, replace=len(wines) < 200, random_state=1)

    good = 0
    for start in range(0, len(rows), 50):               # 4 requests of 50 wines
        batch = rows.iloc[start:start + 50]
        payload = {"dataframe_split": {"columns": list(batch.columns), "data": batch.values.tolist()}}
        response = requests.post(args.url, json=payload, timeout=30)
        response.raise_for_status()
        good += sum(response.json()["predictions"])
    print(f"Sent {len(rows)} wines in 4 requests: the model says {good} of them are good")


if __name__ == "__main__":
    main()
