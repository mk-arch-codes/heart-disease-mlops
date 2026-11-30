PY ?= .venv/bin/python
IMAGE ?= heart-api:local

setup:        ## create .venv and install everything
	uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt

data:         ## download + clean the dataset
	$(PY) -m heart.data

eda:          ## re-run the EDA notebook (refreshes reports/figures)
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

train:        ## train, log to MLflow, save artifacts/model/model.joblib
	$(PY) -m heart.train

mlflow-ui:    ## browse experiment runs at http://localhost:5000
	$(PY) -m mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db

lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

test:
	$(PY) -m pytest -v

serve:        ## run the API locally at http://localhost:8000/docs
	$(PY) -m uvicorn heart.api:app --reload --port 8000

docker-build: ## needs `make train` first
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 8000:8000 $(IMAGE)

.PHONY: setup data eda train mlflow-ui lint test serve docker-build docker-run
