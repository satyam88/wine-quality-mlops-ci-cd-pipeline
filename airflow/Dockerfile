# Training image: Python, the packages and the stage scripts. Every Airflow task runs in it.
#   docker build -f airflow/Dockerfile -t wine-quality-training .
FROM python:3.12-slim

WORKDIR /app
# Shorter logs: no Git in the image, no progress bars
ENV GIT_PYTHON_REFRESH=quiet MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false PYTHONUNBUFFERED=1
RUN apt-get update && apt-get -y upgrade && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY airflow/run_stage.sh .

# Not root
RUN useradd --uid 1000 --create-home trainer
USER 1000

ENTRYPOINT ["bash", "/app/run_stage.sh"]
