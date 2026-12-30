# Wine Quality: an end-to-end MLOps pipeline on Amazon EKS

[![Wine Model - Train and Deploy](https://github.com/satyam88/wine-quality-mlops-ci-cd-pipeline/actions/workflows/ml-pipeline.yml/badge.svg)](https://github.com/satyam88/wine-quality-mlops-ci-cd-pipeline/actions/workflows/ml-pipeline.yml)

A machine learning model that is tested, trained, scanned, deployed, monitored and **retrained automatically**. One `git push` takes a code change through every step to a live HTTPS endpoint on Kubernetes. When the live data starts to look different from the training data, the pipeline retrains the model by itself.

The model predicts whether a red wine is good (quality 7 or higher) from 11 lab measurements ([Kaggle data](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009)). The wine is only the example; the platform around it is the project.

| Area | Tools |
|---|---|
| CI/CD | GitHub Actions, OIDC sign-in to AWS (no stored cloud keys) |
| Orchestration | Apache Airflow 3 on EKS: one DAG, every ML stage in its own pod |
| Machine learning | scikit-learn, MLflow tracking and model registry (`@champion` / `@previous`) |
| Kubernetes | Amazon EKS, KServe, Helm, Gateway API with Envoy Gateway, cert-manager |
| Monitoring | Evidently AI (data drift), Prometheus, Grafana, alert rules |
| Security | gitleaks, Bandit, pip-audit, Trivy (settings and image scan), SBOM, non-root containers |
| AWS | EKS, ECR, Route 53, Network Load Balancer, IAM, EBS |

## The pipeline

![GitHub Actions and the Airflow DAG](docs/images/fig_pipeline.png)

GitHub Actions tests the code, builds the training image and starts the Airflow DAG through its REST API. The DAG runs the eight ML stages on the cluster and answers whether there is a new champion. Only then GitHub Actions builds the model image and deploys it. Evidently AI checks the live requests: when 30% or more of the columns have drifted, the pipeline starts again.

Three gates protect the live model: the **unit tests and security scans**, the **quality gate** on wines the model has never seen (ROC AUC of at least 0.80), and the **champion comparison**: a new model is deployed only if it beats the live one on the same test data.

![The DAG in Airflow: eight stages, four runs, one stopped by the quality gate](docs/screenshots/airflow.jpg)

Four runs of the DAG on a test cluster. In the third one the quality gate was set too high on purpose: the model test fails, and nothing is registered or deployed.

## Docker images (Amazon ECR)

Every promoted model becomes one image with its version as the tag. It is scanned before the push, and an SBOM is kept with the run.

![Amazon ECR: images v1 and v2 of the wine model](docs/screenshots/ecr.jpg)

## Experiments and model registry (MLflow)

Every training run is logged with its settings and scores. The best model is registered, and the alias `@champion` marks the version that is live.

![MLflow runs with validation and test scores](docs/screenshots/mlflow-runs.jpg)
![MLflow model registry: version 2 is the champion](docs/screenshots/mlflow-registry.jpg)

## Monitoring and automatic retraining

The model's requests are compared with the training data, column by column (Kolmogorov-Smirnov test). If 30% or more of the columns have drifted, the pipeline starts again.

![From live traffic to retraining](docs/images/fig_monitoring.png)

**Evidently AI:** the first check found no drift in ordinary wines. After a batch of unusually strong wines, all 11 columns had drifted.

![Evidently dashboard: from 0 to 11 drifted columns](docs/screenshots/evidently.jpg)

**Grafana:** traffic, latency and errors from the gateway, next to the drift numbers from Evidently.

![Grafana dashboard: the model and its data](docs/screenshots/grafana.jpg)

## How a request reaches the model

One load balancer and one HTTPS gateway serve the model and all tools, with one wildcard certificate from Let's Encrypt.

![Request path through the Gateway API](docs/images/fig_request.png)

## The three workflows

| Workflow | Runs when | Does |
|---|---|---|
| **Platform Setup - EKS, MLflow, Monitoring** (`platform.yml`) | Run workflow button, push to `k8s/`, `helm/` or `inference-logger/` | Installs with Helm: AWS Load Balancer Controller, Envoy Gateway (HTTPS), KServe, Prometheus + Grafana (kube-prometheus-stack), Airflow (official chart), MLflow and Evidently (community charts, with a login) and the inference logger (own image: request log + Evidently drift on `/metrics`); points `*.cloudcortex.in` at the cluster |
| **Wine Model - Train and Deploy** (`ml-pipeline.yml`) | push to `src/`, `tests/`, ..., button, data drift | unit tests + security scans → training image to ECR → Airflow DAG: 1 EDA → 2 preprocessing → 3 feature engineering → 4 data split → 5 training → 6 evaluation → 7 model testing → 8 select best model → GitHub Actions: 9 image to Amazon ECR → 10 deploy to Kubernetes → 11 test the live model |
| **Monitoring** (`monitoring.yml`) | every day, button | Drift check of the logged requests, report to Evidently, starts `ml-pipeline.yml` on drift |

> The cluster runs on demand to save cost, so the addresses in this README are not always online.

## Project structure

```
wine-quality-mlops-ci-cd-pipeline/
├── .github/
│   ├── dependabot.yml        # weekly update pull requests (pip, actions)
│   └── workflows/
│       ├── platform.yml      # install the platform on EKS
│       ├── ml-pipeline.yml   # tests, Airflow DAG, deployment
│       └── monitoring.yml    # drift check, retrain on drift
├── k8s/
│   ├── eks-cluster.yaml      # EKS cluster (eksctl)
│   ├── storageclass.yaml     # gp3 disks (EBS CSI driver)
│   ├── gatewayclass.yaml     # Envoy Gateway + AWS NLB
│   ├── gateway.yaml          # HTTPS gateway for *.cloudcortex.in
│   ├── certificate.yaml      # Let's Encrypt wildcard certificate
│   ├── tools-auth.yaml       # login for mlflow. and evidently.
│   ├── monitors.yaml         # what Prometheus collects (logger, Envoy)
│   ├── alert-rules.yaml      # WineDataDrift, WineModelErrors, WineLoggerDown
│   ├── grafana-dashboard.yaml  # dashboard "Wine quality model"
│   ├── airflow.yaml          # Airflow: disk and address
│   └── inferenceservice.yaml # the model on KServe
├── helm/                     # values for the Helm charts
│   ├── kserve-values.yaml
│   ├── mlflow-values.yaml            # community-charts/mlflow
│   ├── evidently-values.yaml         # bjw-s/app-template
│   ├── inference-logger-values.yaml  # bjw-s/app-template
│   ├── airflow-values.yaml           # apache-airflow/airflow
│   └── monitoring-values.yaml        # kube-prometheus-stack
├── airflow/
│   ├── dags/wine_quality_training.py  # the DAG: one task per stage
│   ├── Dockerfile            # training image
│   ├── run_stage.sh          # runs one stage in its pod
│   └── run_dag.py            # used by GitHub Actions: start the DAG, wait, read the answer
├── inference-logger/         # the logger image: app.py, requirements.txt, Dockerfile
├── src/
│   ├── data.py               # download + prepare the data
│   ├── common.py             # file names, MLflow connection, run summary
│   ├── eda.py                # stage 1
│   ├── preprocess.py         # stage 2
│   ├── features.py           # stage 3, also used inside the model
│   ├── split.py              # stage 4: train / validation / test
│   ├── train.py              # stage 5: 4 models, logged to MLflow
│   ├── evaluate.py           # stage 6: compare on validation data
│   ├── final_test.py         # stage 7: quality gate on unseen data
│   ├── select_model.py       # stage 8: beat the champion, register
│   ├── monitor.py            # drift check -> Evidently
│   └── send_traffic.py       # sends test traffic to the live model
├── tests/                    # pytest tests + data/sample.csv
├── docs/                     # diagrams and screenshots
├── request.json              # two wines for the smoke tests
├── requirements.txt
├── pytest.ini
└── .gitignore
```

## Run on your laptop

```bash
conda create -p venv python=3.12 -y
conda activate ./venv
pip install -r requirements.txt
pytest -v
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db   # second terminal
for s in eda preprocess features split train evaluate final_test select_model; do python src/$s.py; done
```

## On EKS

1. `eksctl create cluster -f k8s/eks-cluster.yaml`
2. ECR repositories `wine-quality-model`, `wine-quality-training` and `inference-logger`, Route 53 zone, GitHub OIDC role + EKS access entry,
   secrets `AWS_ROLE_ARN`, `TOOLS_PASSWORD`, variables `AWS_REGION`, `EKS_CLUSTER`, `ECR_REGISTRY`, `HOSTED_ZONE_ID`
3. Push `platform.yml`, `helm/`, `k8s/`, `airflow/dags/`, `inference-logger/`, `src/data.py` and `src/request_log.py` first, wait for **Platform Setup**, then push the rest
4. Model: https://wine-quality.cloudcortex.in/invocations
   Tools (user `admin`, password `TOOLS_PASSWORD`): https://airflow.cloudcortex.in, https://mlflow.cloudcortex.in, https://evidently.cloudcortex.in
   and https://grafana.cloudcortex.in (dashboard "Wine quality model")

The cluster costs about USD 0.40 per hour: delete it when it is not in use (first the model, the `mlops` and `airflow` namespaces and the gateway, then `eksctl delete cluster -f k8s/eks-cluster.yaml`).
