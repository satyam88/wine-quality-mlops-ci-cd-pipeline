# Wine Quality MLOps Pipeline (Module 09)

Predicts whether a red wine is **good** (quality 7 or higher) from 11 lab measurements
(Kaggle: Red Wine Quality). GitHub Actions runs everything on an Amazon EKS cluster:

| Workflow | Runs when | Does |
|---|---|---|
| `platform.yml` | Run workflow button, push to `k8s/` or `helm/` | Installs with Helm: AWS Load Balancer Controller, Envoy Gateway (HTTPS), KServe, Prometheus + Grafana (kube-prometheus-stack), MLflow and Evidently (community charts, with a login) and the inference logger (own image: request log + Evidently drift on `/metrics`); points `*.cloudcortex.in` at the cluster |
| `ml-pipeline.yml` | push to `src/`, `tests/`, ..., button, data drift | test + security (gitleaks, Bandit, pip-audit, Trivy config) → train (MLflow) → build (Trivy image gate, SBOM, Amazon ECR) → deploy (KServe) |
| `monitoring.yml` | every day, button | Drift check of the logged requests, report to Evidently, starts `ml-pipeline.yml` on drift |

## Project structure

```
wine-quality-mlops-ci-cd-pipeline/
├── .github/
│   ├── dependabot.yml        # weekly update pull requests (pip, actions)
│   └── workflows/
│       ├── platform.yml      # install the platform on EKS
│       ├── ml-pipeline.yml   # test, security, train, build, deploy
│       └── monitoring.yml    # drift check, retrain on drift
├── k8s/
│   ├── eks-cluster.yaml      # demo EKS cluster (eksctl)
│   ├── storageclass.yaml     # gp3 disks (EBS CSI driver)
│   ├── gatewayclass.yaml     # Envoy Gateway + AWS NLB
│   ├── gateway.yaml          # HTTPS gateway for *.cloudcortex.in
│   ├── certificate.yaml      # Let's Encrypt wildcard certificate
│   ├── tools-auth.yaml       # login for mlflow. and evidently.
│   ├── monitors.yaml         # what Prometheus collects (logger, Envoy)
│   ├── alert-rules.yaml      # WineDataDrift, WineModelErrors, WineLoggerDown
│   ├── grafana-dashboard.yaml  # dashboard "Wine quality model"
│   └── inferenceservice.yaml # the model on KServe
├── helm/                     # values for the Helm charts
│   ├── kserve-values.yaml
│   ├── mlflow-values.yaml            # community-charts/mlflow
│   ├── evidently-values.yaml         # bjw-s/app-template
│   ├── inference-logger-values.yaml  # bjw-s/app-template
│   └── monitoring-values.yaml        # kube-prometheus-stack
├── inference-logger/         # the logger image: app.py, requirements.txt, Dockerfile
├── src/
│   ├── data.py               # download + prepare the data
│   ├── train.py              # train, quality gate, register, promote
│   ├── monitor.py            # drift check -> Evidently
│   └── send_traffic.py       # demo traffic for the live model
├── tests/                    # pytest tests + data/sample.csv
├── docs/images/              # the pipeline diagrams of the course doc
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
python src/train.py
```

## On EKS

1. `eksctl create cluster -f k8s/eks-cluster.yaml`
2. ECR repositories `wine-quality-model` and `inference-logger`, Route 53 zone, GitHub OIDC role + EKS access entry,
   secrets `AWS_ROLE_ARN`, `TOOLS_PASSWORD`, variables `AWS_REGION`, `EKS_CLUSTER`, `ECR_REGISTRY`, `HOSTED_ZONE_ID`
3. Push `platform.yml`, `helm/`, `k8s/`, `inference-logger/` and `src/data.py` first, wait for **Platform**, then push the rest
4. Model: https://wine-quality.cloudcortex.in/invocations
   Tools (user `admin`, password `TOOLS_PASSWORD`): https://mlflow.cloudcortex.in, https://evidently.cloudcortex.in
   and https://grafana.cloudcortex.in (dashboard "Wine quality model")

Delete everything after class: see the Module 09 document (Costs and Clean Up).
