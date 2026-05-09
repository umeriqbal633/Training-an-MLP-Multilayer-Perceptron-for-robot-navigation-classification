FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir mlflow==2.12.2 scikit-learn==1.4.2 joblib==1.4.0 \
    numpy==1.26.4 pandas==2.2.2 boto3==1.34.0

COPY log_experiments.py .

ENV MODELS_DIR=/app/models
ENV DATA_PATH=/app/data/wall_following_2sensor.csv

EXPOSE 5000

# Default: run the MLflow server. Override CMD to run log_experiments.py
CMD ["mlflow", "server", \
     "--host", "0.0.0.0", \
     "--port", "5000", \
     "--backend-store-uri", "sqlite:///mlflow.db", \
     "--default-artifact-root", "/app/mlruns"]
