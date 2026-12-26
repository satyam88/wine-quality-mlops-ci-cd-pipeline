# Inference logger + monitoring service (the "Evidently monitoring service" with a /metrics endpoint)
#   POST /         KServe sends every request and response of the model here (CloudEvents)
#   GET  /         everything logged so far (JSON Lines), read by src/monitor.py
#   GET  /metrics  data drift of the latest requests, computed with the Evidently library,
#                  in the Prometheus text format; Prometheus collects it every 30 seconds
import json
import os
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, generate_latest

warnings.filterwarnings("ignore")
LOG_FILE = os.getenv("LOG_FILE", "/data/inference-log.jsonl")
REFERENCE = pd.read_csv(os.getenv("REFERENCE_FILE", "/app/reference.csv"))   # the training data
FEATURES = list(REFERENCE.columns)
DEFINITION = DataDefinition(numerical_columns=FEATURES)
LAST_ROWS = 200      # judge the latest 200 wines the model saw (same as src/monitor.py)
MIN_ROWS = 50        # fewer rows than this: not enough traffic to judge
CACHE_SECONDS = 30   # compute the drift at most every 30 seconds

registry = CollectorRegistry()
requests_logged = Counter("wine_logged_requests", "Requests logged from KServe", registry=registry)
rows_checked = Gauge("wine_drift_rows_checked", "Rows in the latest drift check", registry=registry)
drift_share = Gauge("wine_drift_share", "Share of drifted columns (0 to 1)", registry=registry)
drifted_columns = Gauge("wine_drifted_columns", "Number of drifted columns", registry=registry)
column_p_value = Gauge("wine_column_drift_p_value", "KS test p-value per column (below 0.05 = drifted)",
                       ["column"], registry=registry)
good_share = Gauge("wine_predicted_good_share", "Share of the latest predictions that are 'good' (1)",
                   registry=registry)
lock = threading.Lock()
last_check = 0.0


def read_log():
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE) as f:
        return [json.loads(line) for line in f]


def update_metrics():
    """Run the Evidently drift report on the latest requests and set the gauges."""
    global last_check
    with lock:
        if time.time() - last_check < CACHE_SECONDS:
            return
        last_check = time.time()
        records = read_log()
        frames, predictions = [], []
        for r in records:
            if r["type"].endswith("request"):
                req = r["body"]["dataframe_split"]
                frames.append(pd.DataFrame(req["data"], columns=req["columns"]))
            elif r["body"] and "predictions" in r["body"]:
                predictions.extend(r["body"]["predictions"])
        if predictions:
            latest = predictions[-LAST_ROWS:]
            good_share.set(sum(latest) / len(latest))
        current = pd.concat(frames, ignore_index=True).tail(LAST_ROWS)[FEATURES] if frames else pd.DataFrame()
        rows_checked.set(len(current))
        if len(current) < MIN_ROWS:
            return
        snapshot = Report([DataDriftPreset(num_method="ks")]).run(
            Dataset.from_pandas(current, data_definition=DEFINITION),
            Dataset.from_pandas(REFERENCE, data_definition=DEFINITION),
        )
        for metric in snapshot.dict()["metrics"]:
            if metric["metric_name"].startswith("DriftedColumnsCount"):
                drift_share.set(metric["value"]["share"])
                drifted_columns.set(metric["value"]["count"])
            elif metric["metric_name"].startswith("ValueDrift"):
                column_p_value.labels(metric["config"]["column"]).set(metric["value"])


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        record = {
            "id": self.headers.get("ce-id"),
            "type": self.headers.get("ce-type"),
            "time": self.headers.get("ce-time"),
            "body": json.loads(body) if body else None,
        }
        with lock, open(LOG_FILE, "a") as f:
            f.write(json.dumps(record) + "\n")
        if record["type"] and record["type"].endswith("request"):
            requests_logged.inc()
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        if self.path == "/metrics":
            update_metrics()
            data, content_type = generate_latest(registry), CONTENT_TYPE_LATEST
        else:
            data = open(LOG_FILE, "rb").read() if os.path.exists(LOG_FILE) else b""
            content_type = "application/x-ndjson"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass  # keep the pod logs quiet


ThreadingHTTPServer(("", 8080), Handler).serve_forever()
