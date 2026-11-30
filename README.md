# Heart Disease Risk – MLOps Assignment 1

Predicts heart-disease risk from 13 clinical values (UCI Cleveland dataset). The project covers
training with MLflow tracking, a FastAPI service in Docker, CI in GitHub Actions, and deployment to
Kubernetes (k3s) with Prometheus + Grafana monitoring.

- **Live API:** `http://<PUBLIC_IP>/docs` (interactive) · `POST http://<PUBLIC_IP>/predict`
- **Live dashboard:** read-only public link printed by `deploy/setup-vm.sh` (no login needed)
- **Report:** [`reports/report.pdf`](reports/report.pdf) (source: [`reports/report.md`](reports/report.md))
- **Results:** [`results/`](results/) — saved outputs of the CI run: metrics, all MLflow runs, test and container logs

## Folder layout

Code and generated output are kept apart. Scripts never write into code folders.

```
src/heart/            all Python code (one package)
  config.py           paths + column lists
  data.py             download + clean          python -m heart.data
  pipeline.py         preprocessing + model (one scikit-learn Pipeline)
  train.py            tune, compare, log to MLflow, save best   python -m heart.train
  predict.py          load model, score a patient               python -m heart.predict file.json
  api.py              FastAPI app: /predict /health /metrics
notebooks/01_eda.ipynb   EDA (writes figures to reports/figures/)
scripts/send_traffic.py  sends real patients to the API (for the dashboard demo)
scripts/build_report.py  reports/report.md -> reports/report.pdf (needs Chrome)
tests/                pytest: data, model, API
deploy/
  k8s/                Namespace, Deployment, Service, Ingress
  monitoring/         Prometheus/Grafana settings, ServiceMonitor, dashboard
  setup-vm.sh         one-time setup of the cloud VM
.github/workflows/ci.yml
Dockerfile, requirements.txt (everything), requirements-serve.txt (API image only)

data/raw/             downloaded file                 (git-ignored, re-created by heart.data)
data/processed/       cleaned dataset heart.csv       (committed)
artifacts/            everything training produces    (git-ignored, re-created by heart.train)
  model/model.joblib  the model the API serves
  mlflow.db, mlruns/  MLflow runs, metrics, plots, models
  plots/, metrics.json
reports/              report (.md + .pdf), EDA figures, screenshots (committed)
results/              saved outputs of a CI run, so numbers can be checked (committed)
```

## Run locally

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/) (or plain `pip`), plus Docker.

```bash
make setup        # .venv + requirements.txt
make data         # download + clean -> data/processed/heart.csv
make eda          # optional: re-run the EDA notebook
make train        # trains 3 models, logs to MLflow, writes artifacts/model/model.joblib
make mlflow-ui    # http://localhost:5000
make lint test
make serve        # http://localhost:8000/docs
```

Without make: `pip install -r requirements.txt`, then `python -m heart.data`, `python -m heart.train`,
`pytest`.

### Docker

```bash
make train docker-build docker-run
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @tests/sample_patient.json
```

Example answer:

```json
{"prediction": 0, "label": "no heart disease", "probability_of_disease": 0.2001,
 "confidence": 0.7999, "risk_band": "low", "threshold": 0.3161,
 "model": "logistic_regression", "model_version": "20261130-1611-local"}
```

`ca` and `thal` may be left out (the model fills them). Out-of-range or unknown values get a 422.

## CI (GitHub Actions)

`lint → test → train → image`. Each job stops the pipeline on failure.

- **test** uploads `test-results.xml`.
- **train** uploads the model, plus the MLflow database, plots and metrics, as run artifacts. It
  also writes the results table to the run summary.
- **image** builds the container and smoke-tests `/predict` inside it. On `main` it pushes an
  x86 + ARM image to `ghcr.io/mk-arch-codes/heart-disease-mlops`, tagged `latest` and with the commit SHA.

## Deploy (Oracle Cloud Always Free + k3s)

1. Sign up at <https://www.oracle.com/cloud/free/>. A card is needed for identity only. Pick a
   home region; it cannot be changed later.
2. **Compute → Instances → Create**
   - Image: Canonical Ubuntu 24.04.
   - Shape: `VM.Standard.A1.Flex` (Ampere ARM), 2 OCPU / 12 GB. This is inside the free 4 / 24.
   - Keep "assign a public IPv4 address" on and upload your SSH public key.
   - If you get "out of capacity", retry later or try another availability domain.
3. **Networking → your VCN → default security list → Add ingress rule:** source `0.0.0.0/0`,
   TCP, destination port `80`.
4. On GitHub, open the repo's **Packages → heart-disease-mlops → Package settings → Change
   visibility → Public**. The cluster pulls the image without a login.
5. On the VM:

   ```bash
   ssh ubuntu@<PUBLIC_IP>
   git clone https://github.com/mk-arch-codes/heart-disease-mlops.git && cd heart-disease-mlops
   GRAFANA_PASSWORD='<choose one>' ./deploy/setup-vm.sh
   ```

   The script opens port 80 in the VM firewall and installs k3s and helm. It then applies
   `deploy/k8s/`, installs Prometheus + Grafana, and prints the URLs.
6. Check it from your laptop:

   ```bash
   curl http://<PUBLIC_IP>/health
   curl -X POST http://<PUBLIC_IP>/predict -H 'content-type: application/json' -d @tests/sample_patient.json
   python scripts/send_traffic.py http://<PUBLIC_IP> 300   # then watch Grafana
   ```

**Roll out a new build:**
`sudo k3s kubectl -n heart set image deploy/heart-api api=ghcr.io/mk-arch-codes/heart-disease-mlops:<sha>`

**Same manifests on a laptop** (no cloud):
`k3d cluster create heart -p "8088:80@loadbalancer"`, then `kubectl apply -f deploy/k8s/`. The API
is then at `http://localhost:8088`.
