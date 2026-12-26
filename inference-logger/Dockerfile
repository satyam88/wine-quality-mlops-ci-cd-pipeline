# The inference logger + monitoring service. Built, scanned and pushed by platform.yml:
#   docker build -f inference-logger/Dockerfile -t inference-logger .     (from the project folder)

# Stage 1: the reference data = the training data of the model (same download and split as train.py)
FROM python:3.12-slim AS reference
RUN pip install --no-cache-dir pandas==2.3.3 scikit-learn==1.9.1 requests==2.34.2
COPY src/data.py /build/
WORKDIR /build
RUN python -c "from data import download, load_split; download(); load_split()[0].to_csv('reference.csv', index=False)"

# Stage 2: the service (only this stage ends up in the image)
FROM python:3.12-slim
WORKDIR /app
COPY inference-logger/requirements.txt .
# Newest Debian security fixes, the packages, then remove pip (not needed to run)
RUN apt-get update && apt-get -y upgrade && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir -r requirements.txt \
    && rm -rf /usr/local/lib/python3.12/ensurepip/_bundled \
    && python -m pip uninstall -y pip
COPY inference-logger/app.py src/request_log.py ./
COPY --from=reference /build/reference.csv .
ENV PYTHONUNBUFFERED=1 HOME=/tmp
USER 1000
EXPOSE 8080
CMD ["python", "app.py"]
