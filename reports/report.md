# Heart Disease Risk Prediction – End-to-End MLOps

- **Course:** Machine Learning Operations (AIMLCZG523), Assignment 01
- **Repository:** https://github.com/mk-arch-codes/heart-disease-mlops
- **CI run:** https://github.com/mk-arch-codes/heart-disease-mlops/actions/runs/46472089792
- **Live API:** http://&lt;PUBLIC_IP&gt;/docs *(added after deployment)*
- **Live dashboard:** http://grafana.&lt;PUBLIC_IP&gt;.sslip.io/public-dashboards/&lt;token&gt; *(added after deployment)*

All results quoted here are saved in the repo's `results/` folder (see Appendix).

---

## 1. Summary

This project builds a classifier that estimates heart-disease risk from 13 routine clinical values.
It is deployed as a monitored API on a free public Kubernetes cluster.

- **Data:** UCI Cleveland heart-disease data, 303 patients, 46% with disease.
- **Model:** a scikit-learn pipeline (fill gaps → scale → one-hot → model). Three model types were
  tuned with 5-fold cross-validation. Logistic regression won on cross-validated ROC-AUC (0.908).
  On the held-out test set it scores ROC-AUC 0.958.
- **A deliberate choice:** this is a screening tool, and missing a sick patient is worse than a
  false alarm. So the yes/no cut-off is set to catch at least 90% of sick patients, not left at
  0.5. The API also returns a low / medium / high risk band.
- **Experiment tracking:** MLflow logs every grid setting (one run each), the plots, and every
  model. The winner is registered as `heart-disease-classifier`.
- **Delivery:** GitHub Actions runs lint → tests → training → container build and smoke test →
  push of an x86 + ARM image to GitHub Container Registry.
- **Hosting:** k3s (a small, complete Kubernetes) on an Oracle Cloud Always Free ARM VM. Traffic
  comes in through an Ingress. Prometheus + Grafana show request rate, errors, response time and
  predictions per risk band.

## 2. Setup and install

Requirements: Python 3.12, Docker. The full commands are in `README.md`.

```bash
pip install -r requirements.txt      # or: make setup
python -m heart.data                 # download + clean
python -m heart.train                # train + MLflow + save model
pytest                               # 13 tests
docker build -t heart-api . && docker run -p 8000:8000 heart-api
```

There are two requirement files on purpose:

- `requirements.txt` covers everything: notebook, training, tests and lint.
- `requirements-serve.txt` holds only what the API needs. This keeps MLflow and the plotting
  libraries out of the production image.

All versions are pinned.

## 3. Architecture

```mermaid
flowchart TB
  subgraph Dev["1 · Developer laptop"]
    direction LR
    NB[EDA notebook] --> D[(cleaned CSV)] --> T[heart.train] --> ML[(MLflow runs,<br/>plots, registry)]
  end
  subgraph CI["2 · GitHub Actions"]
    direction LR
    L[lint] --> UT[pytest] --> TR[train] --> IMG[build +<br/>smoke test] --> REG[(ghcr.io image<br/>amd64 + arm64)]
  end
  subgraph OCI["3 · Oracle Cloud VM (k3s)"]
    direction LR
    ING[Traefik Ingress :80] --> SVC[Service heart-api] --> P[2 pods:<br/>FastAPI + model]
    PR[Prometheus] -- "reads /metrics<br/>every 15 s" --> P
    GF[Grafana] --> PR
  end
  Dev -- git push --> CI
  REG -- image pull --> P
  User((Reviewer)) -- "POST /predict" --> ING
  User -- "public dashboard" --> GF
```

The model file is copied into the image at build time, so each image tag is one exact model. To
roll back, deploy the previous image tag.

## 4. Data and exploratory analysis

**Source.** `processed.cleveland.data` from the UCI repository. `python -m heart.data` downloads it
and writes `data/processed/heart.csv`.

**Cleaning.**

- `?` is read as missing. Only 6 values are missing: `ca` 4, `thal` 2.
- There are no duplicate rows.
- The original target `num` (0–4) becomes 0 = no disease, 1 = disease.

Missing values are *not* filled in the CSV. The model pipeline fills them, so the API fills a
missing value in exactly the same way during training and at prediction time.

**Class balance.** 164 without disease and 139 with (54% / 46%). That is close enough to balanced
that no resampling was used. All splits are stratified.

![Class balance](figures/class_balance.png)

**Numeric features.**

- A lower top heart rate (`thalach`) and a higher exercise ST depression (`oldpeak`) separate the
  classes best.
- Sick patients are slightly older.
- Cholesterol and resting blood pressure overlap heavily between the classes.

![Numeric features](figures/numeric_histograms.png)

**Category features.**

- `cp = 4` (no chest-pain symptoms) has the highest disease rate, about 73%. A number would
  wrongly suggest an order, so `cp` is one-hot encoded.
- Disease rate rises steadily with `ca` (0 → 3), so `ca` is kept as a count.
- `fbs` barely changes the rate.

![Disease rate per category](figures/category_disease_rate.png)

**Correlation.**

- The features most linked to disease are `thal` (0.53), `ca` (0.46), `exang` (0.43), `oldpeak`
  (0.42), `thalach` (−0.42) and `cp` (0.41).
- No two features are near-copies of each other. The highest pair is `oldpeak`–`slope` at 0.58.
  So all 13 features are kept.

![Correlation heatmap](figures/correlation_heatmap.png)

## 5. Features and models

**Preprocessing** is one scikit-learn `ColumnTransformer` inside the model `Pipeline`:

| group | columns | steps |
|---|---|---|
| numeric | age, trestbps, chol, thalach, oldpeak, ca | median fill → standard scaling |
| yes/no | sex, fbs, exang | most-common fill |
| category | cp, restecg, slope, thal | most-common fill → one-hot (unknown values ignored) |

**Why one pipeline?** The saved file holds the fill values, the scaling and the encoding together
with the model. Nothing can drift between training and serving.

**Models and tuning.**

- The data is split 80/20, stratified. The 20% test set is touched only once, for the final
  numbers.
- Tuning uses `GridSearchCV` on the 80% with 5-fold stratified cross-validation, scored on
  ROC-AUC. Accuracy, precision, recall and F1 are recorded as well.

| model | grid | combos | best setting |
|---|---|---|---|
| Logistic regression | C ∈ {0.01, 0.1, 1, 10}, class_weight ∈ {none, balanced} | 8 | C = 1, balanced |
| Random forest | trees ∈ {200, 400}, max_depth ∈ {none, 4, 8}, min_samples_leaf ∈ {1, 3, 5} | 18 | 400 trees, no depth limit, leaf ≥ 3 |
| Gradient boosting | trees ∈ {100, 200}, learning rate ∈ {0.05, 0.1}, max_depth ∈ {2, 3} | 8 | 100 trees, 0.05, depth 3 |

**Choosing the cut-off.** For each model, cross-validation gives out-of-fold probabilities on the
training set. From these I pick the highest cut-off that still catches ≥ 90% of sick patients. The
test set is never used for this.

**Results** (test set, 61 patients; cut-off as chosen above):

| model | CV ROC-AUC | cut-off | accuracy | precision | recall | F1 | test ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Logistic regression** | **0.908** | 0.316 | 0.820 | 0.730 | 0.964 | 0.831 | **0.958** |
| Random forest | 0.901 | 0.323 | 0.803 | 0.711 | 0.964 | 0.818 | 0.952 |
| Gradient boosting | 0.874 | 0.167 | 0.721 | 0.622 | 1.000 | 0.767 | 0.946 |

These numbers come from a run on a Mac, the same run as the MLflow screenshots below. The CI run on
Linux (`results/train-log.txt`) gives identical numbers for logistic regression and gradient
boosting. Random forest differs slightly there (test accuracy 0.820 instead of 0.803), because tiny
floating-point differences between machines change how its trees are built. The winner is the same.

**Choice.** The winner is chosen on cross-validated ROC-AUC, so the test set stays an honest
check. That choice is logistic regression.

- It is also the simplest and easiest-to-explain model, which suits a medical use.
- The EDA suggested this result: most signals push in one direction.

**The cost of the lower cut-off.** At the default 0.5 cut-off, logistic regression has test recall
0.929 and precision 0.812. At 0.316, recall rises to 0.964 (27 of 28 sick patients caught) and
precision drops to 0.730. That means more false alarms, which is the intended trade for a
screening tool.

![Confusion matrix](figures/logistic_regression_confusion_matrix.png)
![ROC curve](figures/logistic_regression_roc_curve.png)

## 6. Experiment tracking (MLflow)

- **Storage:** tracking uses a local SQLite database (`artifacts/mlflow.db`). Files go to
  `artifacts/mlruns/`.
- **Parent runs:** each model type is one parent run. It holds the best settings, cross-validation
  metrics, test metrics at both cut-offs, the chosen cut-off, the confusion matrix and ROC plots,
  and the fitted pipeline with an input example.
- **Child runs:** each grid setting is a child run with its settings and mean cross-validation
  scores. That is 34 child runs in total, so every combination that was tried is visible and
  sortable.
- **Registry:** the winner is registered in the MLflow model registry as
  `heart-disease-classifier`.
- **CI:** every CI run uploads the MLflow database and files as a downloadable artifact. Every
  pipeline run therefore leaves a full experiment record.

All runs, with their settings and scores, are exported to `results/mlflow_runs.csv` (37 rows: 3
parent runs + 34 child runs).

![MLflow runs: the three model types, with logistic regression expanded to show its 8 grid settings](screenshots/mlflow_runs.png)

![MLflow comparison of the three model types: chosen settings and scores](screenshots/mlflow_compare.png)

![Plots saved with the winning run](screenshots/mlflow_artifacts.png)

![Model registry: heart-disease-classifier, version 1](screenshots/mlflow_registry.png)

## 7. Packaging and reproducibility

- **What gets saved:** `artifacts/model/model.joblib` holds the full pipeline, the cut-off, the
  model name and a version (`<UTC time>-<git sha>`). The same model is also stored as an MLflow
  model. MLflow uses the safer *skops* format, which only loads approved object types.
- **Fixed randomness:** the seed is fixed (42) for the split, the folds and the models. Versions
  are pinned in the requirement files.
- **Rebuild from scratch:** `python -m heart.data && python -m heart.train` recreates everything
  in `artifacts/`.
- **Code and output are kept apart.** `src/`, `tests/` and `deploy/` hold code. Generated output
  goes only to `data/raw/` and `artifacts/` (both git-ignored) or to `reports/`.

## 8. API and container

**Endpoints.**

- `POST /predict` takes one patient as JSON.
  - It is checked by a Pydantic model: allowed values for category fields and sane ranges for
    numbers. Anything else gets a 422.
  - `ca` and `thal` may be left out.
  - It returns `prediction`, `label`, `probability_of_disease`, `confidence`, `risk_band`,
    `threshold`, `model` and `model_version`.
- `GET /health` is used by Kubernetes probes.
- `GET /metrics` is read by Prometheus.
- `GET /docs` is the interactive Swagger page.

**How the answer is worked out.**

- `confidence` is the probability of the class that was returned.
- The risk band is: **low** below the cut-off, **medium** from the cut-off up to 0.75, **high**
  from 0.75.

**Image.**

- Based on `python:3.12-slim`, with serving dependencies only.
- Runs as a non-root user and has a Docker `HEALTHCHECK`.
- `.dockerignore` lets in only `src/`, the model and the serve requirements.
- CI builds it, starts it and calls `/predict` with a sample patient before any push. That is the
  proof that the container works on its own. Output from the CI run (`results/docker_smoke_test_ci.txt`):

```text
{"event": "model_loaded", "version": "20261130-1723-fc238ab"}
{"event": "request", "path": "/health", "status": 200, "ms": 1.39, ...}
{"event": "prediction", "prediction": 0, "risk_band": "low", ...}
{"event": "request", "path": "/predict", "status": 200, "ms": 18.14, ...}

$ curl -X POST localhost:8000/predict -d @tests/sample_patient.json
{"prediction": 0, "label": "no heart disease",
 "probability_of_disease": 0.2001, "confidence": 0.7999,
 "risk_band": "low", "threshold": 0.3161,
 "model": "logistic_regression", "model_version": "20261130-1723-fc238ab"}
```

**Tests** (13, pytest):

- *Data:* `?` becomes missing, the target becomes binary, duplicates are dropped, and the shape of
  the processed dataset is right.
- *Model:* the pipeline copes with missing values, outputs probabilities between 0 and 1, and
  learns above chance. The cut-off search reaches the target recall. The risk-band edges are
  correct.
- *API:* health check, valid patient, missing `ca`/`thal`, bad inputs get a 422, and the metrics
  are exposed.

## 9. CI/CD

`.github/workflows/ci.yml` runs on every push and pull request.

| job | does | leaves behind |
|---|---|---|
| lint | `ruff check` + `ruff format --check` (code and notebook) | inline notes on the changed lines |
| test | `pytest -v` | `test-results.xml` |
| train | `python -m heart.train` | model, MLflow database and files, plots, metrics, log; results table in the run summary |
| image | build, run the container, `POST /predict`; on `main`, push `latest` + `<sha>` for amd64 and arm64 | image in ghcr.io |

- Each job needs the one before it, so a lint or test failure stops the pipeline before any model
  or image is made.
- Deployment to the cluster is a deliberate manual step (`kubectl set image …:<sha>`).
  Auto-deploy would mean storing cluster keys in GitHub, which is more risk than this project
  needs.

![GitHub Actions run 46472089792: all four jobs passed, with the files each job saved](screenshots/ci_pipeline.png)

The per-test output (`results/pytest_ci.txt`, `results/test-results.xml`) and the training log
(`results/train-log.txt`) from this run are saved in the repo.

## 10. Deployment

**Where.** Oracle Cloud Always Free: one ARM VM (Ampere A1, 2 OCPU / 12 GB) running k3s.

- It costs nothing and stays up for as long as the reviewer needs it.
- GKE/EKS/AKS free credits run out after 30–90 days.

**Manifests** (`deploy/k8s/`):

- **Namespace** `heart`.
- **Deployment:**
  - 2 replicas.
  - A rolling update that never drops below 2 ready pods.
  - Readiness and liveness probes on `/health`.
  - CPU and memory requests and limits.
  - Non-root, with a read-only file system.
- **ClusterIP Service.**
- **Ingress** served by k3s's built-in Traefik, exposed on the VM's public IP through k3s's load
  balancer.
- `deploy/setup-vm.sh` does the whole setup in one go.

**Checking the endpoints.**

```bash
curl http://<PUBLIC_IP>/health
curl -X POST http://<PUBLIC_IP>/predict -H 'content-type: application/json' -d @tests/sample_patient.json
```

Screenshots of `kubectl get pods,svc,ingress`, the live `/docs` page and a live `/predict` call:
*Added after the cloud deployment.*

## 11. Monitoring and logging

**Logs.** Each request is written as one JSON line with method, path, status, time taken and
client. Each prediction is written as one JSON line with its outcome (risk band, probability, model
version). The patient's clinical values are not logged: they are health data, and the metrics already
cover monitoring. Read the logs with `kubectl -n heart logs deploy/heart-api`.

**Metrics.** Prometheus reads each pod's `/metrics` every 15 seconds, using a `ServiceMonitor`. It
collects:

- request count and response-time histograms per endpoint and status;
- a custom `heart_predictions_total` counter, split by risk band and model version.

**Dashboard.** The Grafana dashboard "Heart Disease API" is loaded from a ConfigMap. It shows:

- pods up and total predictions;
- error rate and p95 response time;
- requests per second by status;
- p50 / p95 / p99 response time;
- predictions per risk band;
- pod memory.

Reviewers see it through a read-only public dashboard link. That link runs only this dashboard's own
queries. Grafana itself needs a login, so nobody else can browse other cluster data. `/metrics` is
not exposed through the Ingress; only Prometheus, inside the cluster, reads it. A sudden change in the risk-band mix is a simple early
sign that the incoming data has drifted.

Dashboard screenshot under real traffic: *Added after the cloud deployment.*

## 12. Limits and next steps

- **Small data.** 303 patients from one hospital. The test set has 61 patients, so a single
  patient moves recall by about 3.6 points. Results need checking on the other UCI sites
  (Hungary, Switzerland, VA) before any real use.
- **No HTTPS.** Plain HTTP on an IP address is enough for review. Real use would need a domain
  and TLS (for example cert-manager with Let's Encrypt).
- **One node.** k3s runs on a single VM, so 2 replicas protect against a pod crash but not a VM
  failure.
- **No automatic retraining or drift alerts.** The risk-band panel is a manual drift signal. Next
  steps would be Grafana alerts and a scheduled retraining job.

## Appendix: the `results/` folder

These are the saved outputs of CI run 46472089792 (commit `fc238ab`), so the numbers can be checked
without re-running anything.

| file | what it is |
|---|---|
| `metrics.json` | every model's best settings, cut-off, cross-validation and test scores; the winner |
| `train-log.txt` | the training results table as printed in CI |
| `mlflow_runs.csv` | all 37 MLflow runs: settings and scores |
| `plots/` | confusion matrix and ROC curve for each model (test set) |
| `pytest_ci.txt`, `test-results.xml` | the 13 tests, each passed |
| `docker_smoke_test_ci.txt` | the container started in CI and answering `/health` and `/predict` |
