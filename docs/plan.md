# Assignment 1 – Plan of Execution

Goal: a heart-disease risk classifier, trained and tracked with MLflow, served by a
FastAPI app in Docker, deployed to Kubernetes on a free public server, with CI in
GitHub Actions and Prometheus + Grafana monitoring.

## 1. Where to deploy (free, public)

The brief asks for Kubernetes (GKE/EKS/AKS or Minikube) with a Load Balancer or
Ingress. So plain "run a container" hosts (Render, Hugging Face Spaces, Fly) do not
meet the brief on their own.

| Option | Cost | Always on? | Notes |
|---|---|---|---|
| **Oracle Cloud Always Free VM + k3s** (recommended) | ₹0 forever | Yes | ARM VM, up to 4 CPU / 24 GB RAM free. k3s is a small, full Kubernetes. It ships with an Ingress (Traefik), so the API gets a public URL like `http://<ip>.sslip.io/predict`. Enough room for Prometheus + Grafana too. |
| Oracle OKE (managed Kubernetes) on the same free VMs | ₹0 | Yes | Closer to "GKE/EKS/AKS", plus one free Load Balancer. More setup, and may need the account upgraded to pay-as-you-go (still ₹0 if you stay in free limits). |
| Google GKE with the $300 new-account credit | ₹0 for 90 days | Until credit ends | Real GKE. Credit expires; marker may check later. |
| Minikube/k3d on your laptop + Cloudflare quick tunnel | ₹0 | Only while laptop is on | Fallback only. Brief allows local K8s with access instructions. |

Recommendation: **Oracle Always Free VM + k3s.** It is the only option that is free
*and* stays up for as long as the marker needs it.

Things you must know:
- Oracle sign-up asks for a card to verify you. It is not charged on Always Free.
- ARM VMs sometimes show "out of capacity" in busy regions. Retry, or pick a less busy
  home region at sign-up (it cannot be changed later).
- The VM is ARM, so the Docker image is built for both ARM and x86 in CI (one extra
  flag, no extra code).

## 2. Repository layout

Final layout is in `README.md` ("Folder layout"). Rule: code lives in `src/`, `tests/`,
`deploy/`, `notebooks/`; generated output goes only to `data/raw/` and `artifacts/`
(both git-ignored, rebuilt by `make data train`) or `reports/` (committed).

## 3. Steps

Each step ends with a check that proves it works.

1. **Data** – `scripts/download_data.py` pulls `processed.cleveland.data` from UCI
   (303 rows, 14 columns). Clean: `?` in `ca`/`thal` become missing; target `num`
   0–4 becomes 0 = no disease, 1 = disease. Save `data/processed/heart.csv`.
   → check: script runs from clean setup; row/column counts printed.

2. **EDA notebook** – missing values, class balance, histograms of numeric columns,
   correlation heatmap, disease rate by sex / chest-pain type. Short written notes
   under each plot. Plots saved to `reports/figures/` for the report.
   → check: notebook runs top to bottom with "Restart & Run All".

3. **Features + models** – one scikit-learn `Pipeline`:
   numeric columns → fill missing with median → scale;
   categorical columns (`cp`, `restecg`, `slope`, `ca`, `thal`) → fill with most common → one-hot.
   Models: Logistic Regression, Random Forest, and Gradient Boosting.
   Tuning: `GridSearchCV`, 5-fold stratified cross-validation, scored on ROC-AUC.
   Report accuracy, precision, recall, F1, ROC-AUC on a held-out test split.
   → check: `python -m heart.train` prints a results table.

4. **Experiment tracking** – every model and every grid setting is an MLflow run
   (local `mlruns/` folder). Log parameters, metrics, confusion matrix and ROC curve
   images, and the fitted pipeline. Best model saved as an MLflow model **and** as
   `models/model.joblib` (the API loads the joblib file – one file, no MLflow server
   needed in production).
   → check: `mlflow ui` shows all runs; screenshots taken.

5. **Your own touch (for the originality rule)** – this is a medical screen, so
   missing a sick patient is worse than a false alarm. Pick the decision threshold
   on cross-validation to reach a target recall (e.g. ≥ 0.90), not the default 0.5.
   The API returns `prediction`, `confidence`, and a `risk_band` (low / medium / high).
   Document this choice in the report. (Swap for your own idea if you prefer.)

6. **API** – FastAPI. `POST /predict` takes one patient as JSON (validated by a
   Pydantic model with sane ranges), returns prediction + confidence + risk band.
   `GET /health` for Kubernetes probes. `GET /metrics` for Prometheus
   (`prometheus-fastapi-instrumentator` plus a counter of predictions by class).
   Every request logged as one JSON line (method, path, status, time taken).
   → check: pytest with FastAPI's test client.

7. **Tests** – data cleaning (missing values handled, target is 0/1), pipeline (fits
   and predicts on a tiny sample, output shape and probability range), API (valid
   input → 200 with the right fields, bad input → 422).
   → check: `pytest` green locally.

8. **Docker** – `python:3.12-slim`, install requirements, copy `src/`, `api/`,
   `models/`, run with uvicorn as a non-root user, health check.
   → check: `docker build` then `curl` a sample patient to `/predict`.

9. **CI (GitHub Actions)** – one workflow, jobs in order:
   lint (ruff) → tests (pytest) → train (uploads `model.joblib`, metrics and `mlruns/`
   as run artifacts) → build multi-arch image and push to GitHub Container Registry
   (free for public repos), tagged with the commit SHA.
   Any failure stops the pipeline with readable logs.
   → check: green run on GitHub; screenshot.

10. **Deploy** – on the Oracle VM: install k3s, apply `k8s/` manifests
    (Deployment with 2 replicas + probes + resource limits, Service, Ingress).
    Public URL via `sslip.io` (free hostname from the IP, no domain needed).
    Deploy is a manual `kubectl apply` with the new image tag. I'm not adding
    automatic deploy from CI, because it means storing cluster keys in GitHub –
    more risk than an assignment needs.
    → check: `curl http://<ip>.sslip.io/predict` from your laptop; screenshot of
    `kubectl get pods,svc,ingress`.

11. **Monitoring** – install `kube-prometheus-stack` (Prometheus + Grafana) with Helm
    on the same cluster. A `ServiceMonitor` tells Prometheus to read the API's
    `/metrics`. One Grafana dashboard: requests per second, error rate, response time
    (p50/p95), predictions by class. Grafana exposed read-only through the Ingress.
    → check: send traffic with a small script, see graphs move; screenshot.

12. **Report + video** – `reports/report.md` (setup, EDA, model choices, MLflow
    summary, architecture diagram in Mermaid, CI/CD and deployment screenshots, repo
    link, API URL) converted to PDF (~10 pages). Video: you record a short screen
    walk-through; I'll write a script/checklist for it.

## 4. What I need from you

- **You do:** create the Oracle Cloud account and the ARM VM (I'll give exact steps
  and settings), create the GitHub repo, take screenshots, record the video.
- **I do:** all code, notebook, tests, Dockerfile, CI, manifests, monitoring config,
  report draft, and the k3s install script you run on the VM.

## 5. Deliberately left out

- No MLflow tracking server or model registry in the cloud (local `mlruns/` +
  CI artifacts cover "log all runs").
- No Helm chart for our own app (plain manifests are allowed and smaller).
- No auto-deploy from CI (see step 10).
- No HTTPS/domain (sslip.io over HTTP is enough for a marker to call the API).
