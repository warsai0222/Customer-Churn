"""The dashboard calculations must reproduce the figures the original dashboard showed, and every app page must load.

Needs PostgreSQL with the pipeline already run (`make demo`).
"""
from pathlib import Path

import pytest
from sqlalchemy.exc import SQLAlchemyError

from churn import dashboard as D
from churn import db
from churn.config import settings

S = settings()
ROOT = Path(__file__).resolve().parents[1]


def _have_gold() -> bool:
    try:
        return all(db.table_exists("gold", t) for t in ("customers", "customer_actions", "action_playbook"))
    except SQLAlchemyError:
        return False


pytestmark = [pytest.mark.db, pytest.mark.skipif(not _have_gold(), reason="gold tables not available")]


@pytest.fixture(scope="module")
def customers():
    return D.prepare(db.read_df("select * from gold.customers"))


@pytest.fixture(scope="module")
def actions():
    return D.prepare_actions(db.read_df("select * from gold.customer_actions"))


def test_headline_numbers(customers):
    k = D.headline(customers, S.as_of)
    assert (k["customers"], k["churned"]) == (4200, 1768)
    assert round(k["churnRate"], 3) == 0.421 and round(k["churn90"], 3) == 0.182
    assert round(k["monthlyRate"], 3) == 0.512 and round(k["annualRate"], 3) == 0.264
    assert k["renewN"] == 504 and round(k["nonRenewRate"], 3) == 0.589
    assert k["topChannel"] == "Promo offer" and k["lowChannel"] == "Referral" and k["topReason"] == "Not using enough"


def test_customers_over_time(customers):
    s = D.flow_summary(D.flow_rows(customers, customers.signup_date.min(), S.as_of))
    assert (s["peakActive"], s["peakMonth"], s["lastActive"]) == (2787, "2025-10", 2432)
    assert round(s["rateAvg"], 3) == 0.056


def test_annual_deep_dive(customers):
    a = D.annual_summary(customers, S.as_of)
    assert a["eligible"] == 504 and round(a["preShare"], 3) == 0.756 and round(a["renewed"], 3) == 0.411
    assert D.annual_phase(customers, S.as_of).customers.tolist() == [36, 261, 207]


def test_filters_change_the_numbers_consistently(customers):
    d = D.apply_filters(customers, D.Filters(plan_type="annual"))
    assert len(d) == 1539 and round(D.kpi_row(d, len(customers), S.as_of)["churnRate"], 3) == 0.264
    # the annual deep dive ignores the plan-type filter
    assert len(D.apply_filters(customers, D.Filters(plan_type="monthly"), ignore_type=True)) == 4200


def test_wilson_interval_is_sane():
    lo, hi = D.wilson(50, 100)
    assert lo < 0.5 < hi and 0.40 < lo and hi < 0.60 and D.wilson(0, 0) == (0.0, 0.0)


def test_retention_summaries(actions):
    r = D.r_summary(actions)
    assert (r["scored"], r["review"], r["topN"]) == (2293, 139, 309) and round(r["expected"]) == 385
    assert round(D.base_rate(actions), 3) == 0.168
    q, n = D.r_queue(actions, {}, "review")
    assert n == 139 and len(q) == 25
    top, _ = D.r_queue(actions, {})
    assert top.score.is_monotonic_decreasing and len(top) == 25


def test_customer_view_edge_cases(actions):
    pb = D.playbook_map(db.read_df("select * from gold.action_playbook"))
    review_id = actions[actions.situation == "review"].customer_id.iloc[0]
    v = D.customer_view(actions, pb, review_id)
    assert v["review"] and not v["scored"] and v["priority"] == "Check the account first" and v["rank"] is None
    assert D.customer_view(actions, pb, "999999") is None
    low = D.customer_view(actions, pb, actions[actions.situation == "renewal_low"].customer_id.iloc[0])
    assert low["scored"] and low["steps"] and "day 300" in low["timing"]


def test_every_page_loads_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=120).run()
    assert not at.exception
    for page in ("retention", "model", "upload"):
        at.switch_page(f"views/{page}.py").run()
        assert not at.exception, page
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=120)
    at.query_params["cust"] = "35"
    at.switch_page("views/retention.py").run()
    assert not at.exception
    assert any("Suggested first action" in m.value for m in at.markdown)
