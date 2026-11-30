# Results

Saved outputs of CI run
[46472089792](https://github.com/mk-arch-codes/heart-disease-mlops/actions/runs/46472089792)
(commit `fc238ab`). They let you check the numbers in the report without re-running anything. To
regenerate them, run `make data train test`; the new output goes to `artifacts/`.

| file | what it is |
|---|---|
| `metrics.json` | every model's best settings, cut-off, cross-validation and test scores; the winner |
| `train-log.txt` | the training results table as printed in CI |
| `mlflow_runs.csv` | all 37 MLflow runs (3 model types + 34 grid settings): settings and scores |
| `plots/` | confusion matrix and ROC curve for each model (test set) |
| `pytest_ci.txt`, `test-results.xml` | the 13 unit tests, all passed |
| `docker_smoke_test_ci.txt` | the container started in CI and answering `/health` and `/predict` |
