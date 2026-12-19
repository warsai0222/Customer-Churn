"""thresholds.toml: the defaults must equal the values the analysis was built on, and bad edits must be refused."""
import copy

import pytest

from churn import thresholds as th


def test_defaults_match_the_notebook():
    t = th.T
    assert (t.situations.low_usage_per_month, t.situations.falling_drop, t.situations.falling_but_under) == (2.5, 1.5, 4.0)
    assert (t.situations.early_days, t.situations.renewal_start_days, t.situations.renewal_end_days) == (100, 240, 365)
    assert t.flags.tickets_3m == 2
    assert (t.reasons.low_usage_under, t.reasons.classes_under, t.reasons.approaching_renewal_days) == (4.0, 0.5, 270)
    assert th.BAND_EDGES == [0.0, 0.10, 0.20, 0.35, 1.0]
    assert th.BAND_LABELS == ["under 10%", "10-20%", "20-35%", "35% and over"]


def test_band_labels_follow_the_edges():
    assert th.band_labels([0.05, 0.15, 0.40]) == ["under 5%", "5-15%", "15-40%", "40% and over"]


@pytest.mark.parametrize("path,value", [
    (("situations", "renewal_start_days"), 400),      # after the renewal end
    (("situations", "early_days"), 0),
    (("bands", "edges"), [0.2, 0.1, 0.35]),           # not increasing
    (("bands", "edges"), [0.1, 0.2]),                 # must be three
    (("monitoring", "psi_watch"), 0.5),               # above psi_drift
    (("model", "forward_gap_months"), 1),             # labels would overlap
])
def test_invalid_edits_are_refused(path, value):
    bad = copy.deepcopy(th.T)
    setattr(getattr(bad, path[0]), path[1], value)
    with pytest.raises(ValueError):
        th.validate(bad)


def test_editing_a_threshold_changes_the_situation(monkeypatch):
    import pandas as pd

    from churn import scoring
    d = pd.DataFrame({"plan_type": ["monthly"], "tenure_days": [200], "w3": [3.0], "trend": [0.0]})
    assert scoring.situation(d)[0] == "stable"                                   # 3.0 a month is not "low" at the default 2.5
    monkeypatch.setattr(th.T.situations, "low_usage_per_month", 3.5)
    assert scoring.situation(d)[0] == "disengaged"                               # ...but it is when the cut-off is raised to 3.5
