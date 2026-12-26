# Airflow DAG: stages 1-8 of the wine model, from the raw data to the best model.
# Every task starts its own pod on EKS with the training image and runs one script of src/.
#   Started by GitHub Actions (airflow/run_dag.py), which then builds and deploys a new champion.
from datetime import timedelta

from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from airflow.sdk import DAG, Param, chain
from kubernetes.client import models as k8s

# Task name -> script in src/
STAGES = {
    "eda": "eda.py",
    "preprocessing": "preprocess.py",
    "feature_engineering": "features.py",
    "data_split": "split.py",
    "training": "train.py",
    "evaluation": "evaluate.py",
    "model_testing": "final_test.py",
    "select_best_model": "select_model.py",
}

# One small disk for all stages: each DAG run has its own folder on it
disk = k8s.V1Volume(
    name="runs",
    persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(claim_name="pipeline-runs"),
)

with DAG(
    dag_id="wine_quality_training",
    description="EDA -> preprocessing -> features -> split -> training -> evaluation -> testing -> best model",
    schedule=None,                       # no timetable: GitHub Actions starts it
    max_active_runs=1,                   # one training at a time
    params={
        "image": Param(type="string", description="Training image in Amazon ECR, with its tag"),
        "git_commit": Param("manual", type="string", description="Commit of the training code"),
    },
    tags=["mlops", "wine"],
):
    tasks = [
        KubernetesPodOperator(
            task_id=task_id,
            name=task_id.replace("_", "-"),
            image="{{ params.image }}",
            arguments=[script],
            env_vars={
                "RUN_ID": "{{ run_id }}",
                "GITHUB_SHA": "{{ params.git_commit }}",          # train.py saves it in MLflow
                "MLFLOW_TRACKING_URI": "http://mlflow.mlops:5000",
            },
            volumes=[disk],
            volume_mounts=[k8s.V1VolumeMount(name="runs", mount_path="/runs")],
            security_context={"runAsNonRoot": True, "runAsUser": 1000, "fsGroup": 1000},
            container_resources=k8s.V1ResourceRequirements(
                requests={"cpu": "200m", "memory": "512Mi"}, limits={"memory": "1Gi"}),
            # The last stage hands its answer (promoted, model_version) to GitHub Actions
            do_xcom_push=task_id == "select_best_model",
            # Try again after a network problem, but never repeat a failed test or a registration
            retries=0 if task_id in ("model_testing", "select_best_model") else 1,
            retry_delay=timedelta(seconds=30),
            startup_timeout_seconds=300,
        )
        for task_id, script in STAGES.items()
    ]
    chain(*tasks)
