"""Gold layer, model and scoring must reproduce the analysis notebook.

Tests marked `db` need PostgreSQL with the pipeline already run (`make demo`); the reference-file comparisons also
need data/reference (not committed). Everything skips cleanly when its inputs are absent.
"""
import json

import pandas as pd
import pytest
from sqlalchemy.exc import SQLAlchemyError

from churn import db, features, silver
from churn.config import settings

S = settings()
REF = S.reference_dir


def _have_db() -> bool:
    try:
        return db.table_exists("gold", "customer_actions")
    except SQLAlchemyError:
        return False


needs_db = pytest.mark.skipif(not _have_db(), reason="PostgreSQL / pipeline not available")
needs_ref = pytest.mark.skipif(not (REF / "customer_actions.csv").exists(), reason="reference outputs not present")


@pytest.fixture(scope="module")
def snap():
    s = features.build_snapshots(silver.read_usage(), silver.read_subscriptions(), silver.read_flags(), S.as_of, S.horizon_days)
    return s


@pytest.mark.db
@needs_db
def test_snapshot_golden_numbers(snap):
    used = features.training_rows(snap)
    assert len(snap) == 28757 and int((~snap.labelled).sum()) == 7398
    assert len(snap[snap.labelled]) - len(used) == 134              # silent subscribers excluded from learning
    assert len(used) == 21225 and used.customer_id.nunique() == 3620
    assert round(used.y.mean(), 3) == 0.168
    assert round(used[used.plan_type == "annual"].y.mean(), 3) == 0.100
    assert round(used[used.plan_type == "monthly"].y.mean(), 3) == 0.226


@pytest.mark.db
@needs_db
def test_no_future_information_in_features(snap):
    # a snapshot only sees months up to its own month end, and only customers still subscribed on that date
    assert (snap.churn_date.isna() | (snap.churn_date > snap.month_end)).all()
    assert (snap.tenure_days >= 0).all()


@pytest.mark.db
@needs_db
def test_model_card_matches_notebook():
    card = db.read_df("select * from gold.model_card order by trained_at desc limit 1").iloc[0]
    m = json.loads(card.metrics_json)
    assert round(m["cv"]["XGBoost, + usage"]["auc_all"], 3) == 0.822
    assert round(m["cv"]["XGBoost, + usage"]["pr_auc"], 3) == 0.518
    assert round(m["forward"]["XGBoost, + usage"]["forward_auc"], 3) == 0.804
    assert m["cv"]["XGBoost, + usage"]["auc_all"] > m["cv"]["XGBoost, subscription only"]["auc_all"]   # usage adds signal


@pytest.mark.db
@needs_db
def test_scoring_golden_numbers():
    a = db.read_df("select * from gold.customer_actions")
    sc = a[a.status == "scored"]
    assert len(a) == 2432 and len(sc) == 2293 and a.customer_id.is_unique
    assert a.situation.value_counts().to_dict() == {"stable": 1113, "disengaged": 629, "renewal_low": 160, "renewal_ok": 145,
                                                    "review": 139, "renewed": 133, "early": 113}
    assert sc.risk_band.value_counts().reindex(["under 10%", "10-20%", "20-35%", "35% and over"]).tolist() == [1153, 523, 308, 309]
    assert round(sc.risk_score.sum()) == 385
    assert int(a.flag_tickets.sum()) == 196 and int(a.flag_promo.sum()) == 178
    assert sc.risk_score.between(0, 1).all()


@pytest.mark.db
@needs_db
def test_renewal_window_is_240_to_364_days():
    a = db.read_df("select * from gold.customer_actions")
    r = a[a.situation.isin(["renewal_low", "renewal_ok"])]
    assert r.tenure_days.between(240, 364).all() and (r.plan_type == "annual").all()
    assert (a[a.situation == "renewed"].tenure_days >= 365).all()


@pytest.mark.db
@needs_db
@needs_ref
def test_actions_match_notebook_row_by_row():
    ref = pd.read_csv(REF / "customer_actions.csv").fillna({"reason_1": "", "reason_2": "", "reason_3": ""})
    new = db.read_df("select * from gold.customer_actions").fillna({"reason_1": "", "reason_2": "", "reason_3": ""})
    m = ref.merge(new, on="customer_id", suffixes=("_r", "_n"))
    assert len(m) == len(ref) == len(new)
    assert (m.situation_r == m.situation_n).all()
    assert (m.risk_score_r - m.risk_score_n).abs().max() < 0.0015
    for c in ("risk_band", "reason_1", "reason_2", "reason_3", "flag_tickets", "flag_promo", "status"):
        assert (m[c + "_r"] == m[c + "_n"]).all(), c
