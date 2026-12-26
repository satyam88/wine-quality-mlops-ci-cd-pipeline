# Used by ml-pipeline.yml: start the Airflow DAG, wait for it and hand its result to the next jobs.
#     python airflow/run_dag.py
# Needs AIRFLOW_URL, AIRFLOW_PASSWORD, IMAGE, RUN_ID and GITHUB_SHA.
import json
import os
import re
import sys
import time

import requests

URL = os.getenv("AIRFLOW_URL", "http://127.0.0.1:8080")
DAG = f"{URL}/api/v2/dags/wine_quality_training"
RUN_ID = os.environ["RUN_ID"]
TIMEOUT = 40 * 60                        # seconds


def call(method, url, **kwargs):
    """One API request; tries again when the connection drops for a moment."""
    for attempt in range(6):
        try:
            response = requests.request(method, url, timeout=30, **kwargs)
            if response.status_code < 500:
                return response
        except requests.ConnectionError:
            pass
        time.sleep(10)
    sys.exit(f"Airflow does not answer: {url}")


def stage_output(run, task, auth):
    """What the stage script printed. Airflow marks these lines with [base], the pod's container."""
    log = call("GET", f"{run}/taskInstances/{task['task_id']}/logs/{task['try_number']}",
               headers={**auth, "Accept": "application/x-ndjson"}).text
    events = [str(json.loads(line).get("event")) for line in log.splitlines()]
    text = "\n".join(e.removeprefix("[base] ") for e in events if e.startswith("[base] "))
    return re.sub(r"(?m)^\d{4}-\d\d-\d\dT\S+Z ?", "", text)      # empty lines carry a time stamp


def write(variable, text):
    """Append to a GitHub Actions file (job outputs or summary page)."""
    if os.getenv(variable):
        with open(os.environ[variable], "a") as f:
            f.write(text + "\n")


def main():
    # 1. Log in: the API gives a token for the user and password
    login = call("POST", f"{URL}/auth/token",
                 json={"username": "admin", "password": os.environ["AIRFLOW_PASSWORD"]})
    if not login.ok:
        sys.exit(f"Airflow login failed ({login.status_code}): is TOOLS_PASSWORD the one of Platform Setup?")
    auth = {"Authorization": f"Bearer {login.json()['access_token']}"}

    # 2. Start the DAG. 409 = this run exists already (the first answer got lost)
    start = call("POST", f"{DAG}/dagRuns", headers=auth, json={
        "dag_run_id": RUN_ID, "logical_date": None,
        "conf": {"image": os.environ["IMAGE"], "git_commit": os.getenv("GITHUB_SHA", "local")}})
    if not start.ok and start.status_code != 409:
        sys.exit(f"Could not start the DAG ({start.status_code}): {start.text}")
    print(f"Started {RUN_ID}: https://airflow.cloudcortex.in/dags/wine_quality_training/runs/{RUN_ID}")

    # 3. Wait, and print every stage when its state changes
    run, seen, deadline = f"{DAG}/dagRuns/{RUN_ID}", {}, time.time() + TIMEOUT
    while True:
        state = call("GET", run, headers=auth).json()["state"]
        tasks = call("GET", f"{run}/taskInstances", headers=auth).json()["task_instances"]
        for t in tasks:
            if t["state"] and seen.get(t["task_id"]) != t["state"]:
                seen[t["task_id"]] = t["state"]
                print(f"{time.strftime('%H:%M:%S')}  {t['task_id']}: {t['state']}", flush=True)
        if state in ("success", "failed"):
            break
        if time.time() > deadline:
            sys.exit("The DAG did not finish in time")
        time.sleep(10)

    # 4. The results of every stage, in the log and on the summary page of the GitHub Actions run
    tasks.sort(key=lambda t: t["start_date"] or "9")
    rows = "\n".join(f"| {t['task_id']} | {t['state']} | {t['duration'] or 0:.0f} s |" for t in tasks)
    write("GITHUB_STEP_SUMMARY", f"### Airflow DAG: {state}\n\n| Stage | Result | Time |\n|---|---|---|\n{rows}\n")
    for t in tasks:
        if t["state"] in ("success", "failed"):
            text = stage_output(run, t, auth)
            print(f"\n===== {t['task_id']}: {t['state']}\n{text}")
            write("GITHUB_STEP_SUMMARY", text[max(text.rfind("### "), 0):] + "\n")
    if state == "failed":
        sys.exit("The DAG failed: nothing is built or deployed")

    # 5. The answer of select_model.py: promoted, and the version when there is a new champion
    result = call("GET", f"{run}/taskInstances/select_best_model/xcomEntries/return_value",
                  headers=auth).json()["value"]
    print("Result:", result)
    for name, value in result.items():
        write("GITHUB_OUTPUT", f"{name}={value}")


if __name__ == "__main__":
    main()
