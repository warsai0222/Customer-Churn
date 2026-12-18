.PHONY: monitor help setup data up down bronze silver gold train score pipeline mlflow mlflow-stop app test test-fast lint demo clean-db

SHELL := /bin/bash
PY := .venv/bin/python
# every target sees the settings in .env (copy .env.example first)
ifneq (,$(wildcard .env))
include .env
export
endif
MLFLOW_LOG := mlartifacts/mlflow-server.log
MLFLOW_PID := mlartifacts/mlflow-server.pid

help:  ## list the commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/ -/' | sort

setup:  ## create the virtualenv and install everything
	uv venv --python 3.13 && uv sync && uv pip install -e .
	@test -f .env || cp .env.example .env

data:  ## copy the raw CSVs from DATA_SRC (set in .env) into data/raw
	@test -n "$(DATA_SRC)" || (echo "Set DATA_SRC in .env to the folder holding subscriptions.csv and usage.csv"; exit 1)
	mkdir -p data/raw && cp "$(DATA_SRC)/subscriptions.csv" "$(DATA_SRC)/usage.csv" data/raw/

up:  ## start PostgreSQL (Docker) and wait until it is ready
	docker compose up -d --wait

down:  ## stop PostgreSQL (data is kept)
	docker compose down

bronze:  ## raw CSVs -> bronze tables
	$(PY) -m churn bronze

silver:  ## bronze -> cleaned, checked silver tables
	$(PY) -m churn silver

gold:  ## silver -> monthly snapshots with features and labels
	$(PY) -m churn gold

train:  ## train the models, log to MLflow, promote the champion (needs `make mlflow`)
	$(PY) -m churn train

score:  ## score current customers and build next-best actions
	$(PY) -m churn score

monitor:  ## check for data drift and model decay; add RETRAIN=1 to retrain and promote when needed
	$(PY) -m churn monitor $(if $(RETRAIN),--retrain-if-needed)

pipeline:  ## run every step in order (needs `make up` and `make mlflow`)
	$(PY) -m churn all

mlflow:  ## start the MLflow tracking server in the background (http://127.0.0.1:5000)
	@mkdir -p mlartifacts
	@if [ -f $(MLFLOW_PID) ] && kill -0 $$(cat $(MLFLOW_PID)) 2>/dev/null; then echo "MLflow already running (pid $$(cat $(MLFLOW_PID)))"; else \
	  nohup .venv/bin/mlflow server --backend-store-uri "postgresql+psycopg://$(POSTGRES_USER):$(POSTGRES_PASSWORD)@$(POSTGRES_HOST):$(POSTGRES_PORT)/mlflow" \
	    --artifacts-destination ./mlartifacts --serve-artifacts --host $(MLFLOW_HOST) --port $(MLFLOW_PORT) > $(MLFLOW_LOG) 2>&1 & echo $$! > $(MLFLOW_PID); \
	  sleep 12; echo "MLflow at $(MLFLOW_TRACKING_URI) (pid $$(cat $(MLFLOW_PID)))"; fi

mlflow-stop:  ## stop the MLflow server started by `make mlflow`
	@if [ -f $(MLFLOW_PID) ]; then kill $$(cat $(MLFLOW_PID)) 2>/dev/null; rm -f $(MLFLOW_PID); echo stopped; else echo "not running"; fi

app:  ## launch the Streamlit app
	.venv/bin/streamlit run app/Home.py

test:  ## all tests (needs PostgreSQL, MLflow and the pipeline to have run)
	$(PY) -m pytest -v

test-fast:  ## tests that need no database
	$(PY) -m pytest -v -m "not db"

lint:  ## style checks
	.venv/bin/ruff check src tests
	.venv/bin/ruff check app --select E9,F

demo: up mlflow pipeline  ## one command: database, MLflow, full pipeline; then `make app`
	@echo; echo "Ready. Run: make app    MLflow UI: $(MLFLOW_TRACKING_URI)"

clean-db:  ## DELETE all database data and start fresh (asks first)
	@read -p "This deletes the local database volume. Type yes to continue: " a && [ "$$a" = yes ] && docker compose down -v
