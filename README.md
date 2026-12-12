# Wine Quality MLOps Pipeline (Module 09)

Predicts whether a red wine is **good** (quality 7 or higher) from 11 lab measurements
(Kaggle: Red Wine Quality). GitHub Actions runs everything on an Amazon EKS cluster:

| Workflow | Runs when | Does |
|---|---|---|
| `platform.yml` | Run workflow button, push to `k8s/` | Installs the AWS Load Balancer Controller, Envoy Gateway, KServe, MLflow, the Evidently UI and the inference logger |
| `ml-pipeline.yml` | push to `src/`, `tests/`, ..., button, data drift | test → train (MLflow) → build (Amazon ECR) → deploy (KServe) |
| `monitoring.yml` | every day, button | Drift check of the logged requests, report to Evidently, starts `ml-pipeline.yml` on drift |

## Project structure

```
wine-quality-mlops-ci-cd-pipeline/
├── .github/workflows/
│   ├── platform.yml          # install the platform on EKS
│   ├── ml-pipeline.yml       # test, train, build, deploy
│   └── monitoring.yml        # drift check, retrain on drift
├── k8s/
│   ├── eks-cluster.yaml      # demo EKS cluster (eksctl)
│   ├── storageclass.yaml     # gp3 disks (EBS CSI driver)
│   ├── gatewayclass.yaml     # Envoy Gateway + AWS NLB
│   ├── mlflow.yaml           # MLflow server (namespace mlops)
│   ├── evidently.yaml        # Evidently UI (namespace mlops)
│   ├── inference-logger.yaml # stores every request and response
│   └── inferenceservice.yaml # the model on KServe
├── src/
│   ├── data.py               # download + prepare the data
│   ├── train.py              # train, quality gate, register, promote
│   ├── monitor.py            # drift check -> Evidently
│   └── send_traffic.py       # demo traffic for the live model
├── tests/                    # pytest tests + data/sample.csv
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
2. ECR repository `wine-quality-model`, Route 53 zone, GitHub OIDC role + EKS access entry,
   secret `AWS_ROLE_ARN`, variables `AWS_REGION`, `EKS_CLUSTER`, `ECR_REGISTRY`, `HOSTED_ZONE_ID`
3. Push `platform.yml` + `k8s/` first, wait for **Platform**, then push the rest
4. UIs: `kubectl port-forward -n mlops svc/mlflow 5000:5000` and `kubectl port-forward -n mlops svc/evidently 8000:8000`

Delete everything after class: see the Module 09 document (Costs and Clean Up).
