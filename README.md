# Churn risk platform

A subscription churn project taken from a notebook to a working platform: a **bronze / silver / gold** data pipeline in PostgreSQL,
an **XGBoost** churn-risk model tracked in **MLflow**, and a **Streamlit** app that shows the dashboard, the customers most at risk and a
suggested next action for each. The data is refreshed **once a month** by uploading two files.

## Architecture

```mermaid
flowchart LR
  A[subscriptions.csv<br/>usage.csv] --> B[(bronze<br/>raw text + load log)]
  B --> C[(silver<br/>cleaned, typed, checked)]
  C --> D[(gold<br/>snapshots, customers)]
  D --> E[Train model<br/>XGBoost + SHAP]
  E <--> F[MLflow<br/>runs + registry]
  F --> G[Score + next best action]
  D --> G
  G --> H[(gold<br/>scores, actions, run log)]
  H --> I[Streamlit app]
  A -. monthly upload .-> I
```

| Layer | What it holds | Code |
|---|---|---|
| Bronze | The files exactly as received, plus a load log (a repeated file is skipped by its checksum) | `src/churn/bronze.py` |
| Silver | Duplicates dropped, text and dates typed, data-quality checks | `src/churn/silver.py` |
| Gold | Month-end snapshots with features and a 90-day churn label, a customer table, scores, actions | `features.py`, `marts.py`, `scoring.py` |
| Model | Four models compared; the best is registered in MLflow as `churn-risk-xgb@champion` | `model.py` |
| App | Reads **gold only**: Overview, Retention, Model, Monthly update | `app/` |

See [docs/HOSTING.md](docs/HOSTING.md) to run everything online instead of on your computer.

## Run it

Needs Docker and [uv](https://docs.astral.sh/uv/). The two CSV files are included in `data/raw`.

```bash
make setup                 # virtualenv + dependencies, creates .env
make demo                  # PostgreSQL, MLflow, then the whole pipeline
make app                   # Streamlit at http://localhost:8501
make test                  # parity tests against the notebook's numbers
```

`make help` lists every command. MLflow is at http://127.0.0.1:5000; stop it with `make mlflow-stop`.

## Monthly update

Open **Monthly update** in the app and upload the new `subscriptions.csv` and `usage.csv`.

- Each upload is a **full extract**, not just the new rows.
- The dashboard date is the end of the latest usage month in the files.
- Both files are checked in memory first (columns, dates, no sign-ups after that date). Nothing is stored if a check fails.
- An older extract than the one loaded is refused unless you tick the rollback box.
- The upload scores customers with the current champion model. Retraining runs separately from the command line (`make train`), so the app never exposes the MLflow server.
- Afterwards the page shows what changed: customers who moved into the highest risk band, the biggest risers and new customers.

The same flow runs from the command line: `python -m churn --as-of 2025-12-31 all`.

## Monitoring and retraining (background, not in the app)

`make monitor` (or `python -m churn monitor`) checks whether the model is still fit for purpose. Run it once a month after the update.

- **Input drift:** each model input is compared with the data the champion was trained on, using PSI (under 0.10 stable, 0.10-0.25 watch, over 0.25 drift). Tenure is reported but never counted, because a customer base ages by itself.
- **Score drift:** the same comparison on the risk scores.
- **Real accuracy:** each month's scores are kept; once a prediction's 90 days are over, AUC and the predicted-vs-actual cancellation rate are measured on it (needs about 200 finished predictions).
- **Decision:** `ok`, `watch` or `retrain`. Retrain is recommended when scores or three or more inputs drift, accuracy falls by 0.05 AUC, calibration is off by 5 points, or the model is over 180 days old. The rules are in `monitor.decide`.
- `make monitor RETRAIN=1` also retrains when needed. The new version becomes champion only if its forward-in-time AUC is within 0.01 of the old one; otherwise it is kept as `challenger`.
- Results go to `gold.monitor_log`, `gold.drift_features` and the MLflow experiment `churn-monitoring`.

## Thresholds

Every cut-off (what counts as low usage, the renewal window, the risk bands, the display minimums, the drift limits) lives in
[`src/churn/thresholds.toml`](src/churn/thresholds.toml), with a note on what each one does and where it came from. Edit a number and run
`make score` (or the monthly update) to apply it. The file is validated on load, and `tests/test_thresholds.py` pins the defaults to the values
the analysis was built on. Most are judgement calls made from the notebook's charts, not tuned values.

## Method in brief

- A customer's label is whether they cancel within **90 days** of a month-end snapshot. Snapshots are grouped by customer for cross-validation, and a forward-in-time test checks the model on later months.
- Customers with no usage rows at all are marked "needs review" and are not scored.
- Risk bands: under 10%, 10–20%, 20–35%, 35% and over.
- Each customer gets a situation (for example *renewal at risk*, *usage dropped*) and a suggested first action from `src/churn/playbook.py`. These are ideas to test, not proven fixes.

On the demo data: cross-validated AUC 0.82, forward-in-time AUC 0.80, 2,432 subscribed customers at 31 Dec 2025, about 385 expected cancellations in the next 90 days.

## Tests and CI

`tests/` reproduces the notebook's numbers at each layer (silver, gold, scoring, dashboard figures), exercises the upload checks and loads every app page headlessly.
GitHub Actions runs lint and the tests with a PostgreSQL service. CI does not run the full pipeline (it needs MLflow and a trained model), so the tests that read the scored tables skip themselves there and run locally after `make demo`.

## Data and privacy

The dataset is the Data Career School "Customer Churn Analysis" practice lab, included in `data/raw` for the demo. `data/reference` holds the notebook's outputs that the parity tests compare against. The app shows customer IDs, so don't expose a deployed copy publicly without masking them.
`.env.example` holds development-only credentials for the local database.
