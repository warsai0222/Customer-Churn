"""Drift maths and the retrain rules. The last test runs the monitor against the live database."""
import numpy as np
import pandas as pd
import pytest
from sqlalchemy.exc import SQLAlchemyError

from churn import db, monitor

rng = np.random.default_rng(0)


def test_psi_is_near_zero_for_the_same_distribution():
    a, b = pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(0, 1, 5000))
    assert monitor.psi_numeric(a, b) < 0.05


def test_psi_flags_a_shifted_distribution():
    a, b = pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(1.0, 1, 5000))
    assert monitor.status_of(monitor.psi_numeric(a, b)) == "drift"


def test_psi_counts_missing_values_and_new_categories():
    a = pd.Series([1.0] * 50 + [2.0] * 50)
    assert monitor.psi_numeric(a, pd.Series([1.0] * 50 + [np.nan] * 50)) > 0.25
    assert monitor.psi_categorical(pd.Series(["a"] * 90 + ["b"] * 10), pd.Series(["a"] * 40 + ["c"] * 60)) > 0.25


def _d(**kw):
    base = {"score_psi": 0.02, "n_drifted": 0, "n_watch": 0, "realised_auc": None, "trained_auc": 0.80,
            "calibration_gap": None, "n_matured": 0, "model_age_days": 30}
    return monitor.decide(**{**base, **kw})


def test_decision_rules():
    assert _d()[0] == "ok"
    assert _d(n_watch=1)[0] == "watch"
    assert _d(score_psi=0.3)[0] == "retrain"
    assert _d(n_drifted=3)[0] == "retrain"
    assert _d(model_age_days=200)[0] == "retrain"
    assert _d(realised_auc=0.70, n_matured=500)[0] == "retrain"
    assert _d(realised_auc=0.70, n_matured=50)[0] == "ok"          # too few finished predictions to trust the AUC


def _ready() -> bool:
    try:
        return db.table_exists("gold", "model_card") and db.table_exists("gold", "customer_snapshots")
    except SQLAlchemyError:
        return False


@pytest.mark.db
@pytest.mark.skipif(not _ready(), reason="needs the pipeline and MLflow")
def test_monitor_run_writes_a_log_row():
    r = monitor.run()
    assert r["decision"] in {"ok", "watch", "retrain"}
    n = db.read_df("select count(*) n from gold.drift_features where as_of = :a", a=pd.Timestamp(r["as_of"])).n.iloc[0]
    assert n == len(monitor.NUMERIC) + len(monitor.CAT)


def test_ageing_base_is_not_counted_as_drift():
    ref = pd.DataFrame({c: rng.normal(0, 1, 2000) for c in monitor.NUMERIC})
    cur = ref.sample(1000, random_state=1).reset_index(drop=True)
    for c in monitor.CAT:
        ref[c] = cur[c] = "x"
    cur["tenure_days"] = cur.tenure_days + 5
    f = monitor.feature_drift(ref, cur).set_index("feature")
    assert f.loc["tenure_days", "status"] == "ageing"
