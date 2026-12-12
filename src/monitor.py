# Compare the latest requests the live model received with the training data,
# send the drift report to the Evidently UI, and tell the pipeline whether to retrain.
#     python src/monitor.py      (needs the port-forwards to the logger and to Evidently)
import json
import os

import pandas as pd
import requests
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import counter_panel, line_plot_panel
from evidently.ui.workspace import RemoteWorkspace

from data import download, load_split, set_output

LOGGER_URL = os.getenv("LOGGER_URL", "http://127.0.0.1:8090/")
EVIDENTLY_URL = os.getenv("EVIDENTLY_URL", "http://127.0.0.1:8000")
PROJECT = "Wine quality model monitoring"
LAST_ROWS = 200      # check the latest 200 wines the model saw
MIN_ROWS = 50        # fewer rows than this: not enough traffic to judge
DRIFT_LIMIT = 0.3    # retrain when 30% or more of the columns have drifted


def read_logged_requests():
    """The inference logger stores every request KServe served (JSON Lines)."""
    lines = requests.get(LOGGER_URL, timeout=30).text.splitlines()
    batches = []
    for record in map(json.loads, lines):
        if record["type"].endswith("request"):
            req = record["body"]["dataframe_split"]
            batches.append(pd.DataFrame(req["data"], columns=req["columns"]))
    return pd.concat(batches, ignore_index=True) if batches else pd.DataFrame()


def get_project(ws):
    """Find the Evidently project, or create it with two dashboard panels."""
    for project in ws.search_project(PROJECT):
        return project
    project = ws.create_project(PROJECT)
    project.description = "Data drift of the requests sent to the KServe wine-quality model"
    project.save()
    project.dashboard.add_panel(counter_panel(
        title="Drifted columns (latest check)",
        values=[PanelMetric(legend="count", metric="DriftedColumnsCount", metric_labels={"value_type": "count"})],
        size="half",
    ))
    project.dashboard.add_panel(line_plot_panel(
        title="Share of drifted columns",
        values=[PanelMetric(legend="share", metric="DriftedColumnsCount", metric_labels={"value_type": "share"})],
        size="half",
    ))
    return project


def main():
    download()
    X_train, _, _, _ = load_split()          # the "normal" the model was trained on
    features = list(X_train.columns)

    logged = read_logged_requests()
    if len(logged) < MIN_ROWS:
        print(f"Only {len(logged)} logged rows: not enough traffic to check for drift")
        set_output("drift", "false")
        return
    current = logged.tail(LAST_ROWS)[features]

    definition = DataDefinition(numerical_columns=features)
    # ks = Kolmogorov-Smirnov test: a column has drifted when its p-value is below 0.05
    snapshot = Report([DataDriftPreset(num_method="ks")]).run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(X_train, data_definition=definition),
        name="Drift check",
    )
    ws = RemoteWorkspace(EVIDENTLY_URL)
    ws.add_run(get_project(ws).id, snapshot, include_data=False)

    drifted = snapshot.dict()["metrics"][0]["value"]      # DriftedColumnsCount
    print(f"Checked the latest {len(current)} requests: {int(drifted['count'])} of {len(features)} "
          f"columns drifted (share {drifted['share']:.2f})")
    drift = drifted["share"] >= DRIFT_LIMIT
    print("Data drift detected: the model should be retrained" if drift else "No significant drift")
    set_output("drift", str(drift).lower())


if __name__ == "__main__":
    main()
