"""Reads thresholds.toml (every editable cut-off in one place) and checks the values make sense.

    from .thresholds import T
    T.situations.low_usage_per_month
"""
from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

PATH = Path(__file__).with_name("thresholds.toml")


def _ns(d: dict) -> SimpleNamespace:
    return SimpleNamespace(**{k: _ns(v) if isinstance(v, dict) else v for k, v in d.items()})


def band_labels(edges: list[float]) -> list[str]:
    """[0.10, 0.20, 0.35] -> ['under 10%', '10-20%', '20-35%', '35% and over']."""
    e = [f"{x:.0%}" for x in edges]
    return [f"under {e[0]}", f"{e[0][:-1]}-{e[1]}", f"{e[1][:-1]}-{e[2]}", f"{e[2]} and over"]


def validate(t: SimpleNamespace) -> None:
    s, b = t.situations, t.bands
    problems = []
    if not (s.low_usage_per_month > 0 and s.falling_drop > 0 and s.falling_but_under > 0):
        problems.append("situations: the usage cut-offs must be above 0")
    if not 0 < s.early_days < s.renewal_start_days < s.renewal_end_days:
        problems.append("situations: need 0 < early_days < renewal_start_days < renewal_end_days")
    if not (len(b.edges) == 3 and all(0 < x < 1 for x in b.edges) and list(b.edges) == sorted(set(b.edges))):
        problems.append("bands.edges: need exactly three increasing values between 0 and 1")
    if not 0 < t.monitoring.psi_watch < t.monitoring.psi_drift:
        problems.append("monitoring: need 0 < psi_watch < psi_drift")
    if not (t.model.cv_folds >= 2 and t.model.forward_test_months >= 1 and t.model.forward_gap_months >= 3):
        problems.append("model: cv_folds >= 2, forward_test_months >= 1, forward_gap_months >= 3 (90-day labels need a gap)")
    if problems:
        raise ValueError("Invalid thresholds.toml:\n  " + "\n  ".join(problems))


@lru_cache(maxsize=1)
def load() -> SimpleNamespace:
    t = _ns(tomllib.loads(PATH.read_text()))
    validate(t)
    return t


T = load()
BAND_EDGES = [0.0, *T.bands.edges, 1.0]
BAND_LABELS = band_labels(T.bands.edges)
