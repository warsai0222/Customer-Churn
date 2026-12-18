"""The silver layer must reproduce the analysis notebook's cleaned files exactly.

Golden numbers are fixed in the test. The row-by-row comparison with the notebook's CSV outputs runs when those
reference files are present locally (they are not committed).
"""
import pandas as pd
import pytest

from churn import silver
from churn.config import settings

S = settings()
RAW = S.raw_dir
REF = S.reference_dir

needs_raw = pytest.mark.skipif(not (RAW / "subscriptions.csv").exists(), reason="raw data not present")
needs_ref = pytest.mark.skipif(not (REF / "subscriptions_clean.csv").exists(), reason="reference outputs not present")


@pytest.fixture(scope="module")
def cleaned():
    subs = silver.clean_subscriptions(pd.read_csv(RAW / "subscriptions.csv", dtype=str), S.as_of)
    usage, flags, stats = silver.clean_usage(pd.read_csv(RAW / "usage.csv", dtype=str), subs, S.as_of)
    return subs, usage, flags, stats


@needs_raw
def test_golden_numbers(cleaned):
    subs, usage, flags, stats = cleaned
    assert len(subs) == 4200 and int(subs.churn.sum()) == 1768
    assert stats["exact_duplicates_dropped"] == 160 and len(usage) == 30525
    assert stats["usage_partial_customers"] == 139 and stats["heavy_user_customers"] == 28
    assert stats["minutes_blank_flagged"] == 448
    assert all(c.passed for c in silver.check_subscriptions(subs) + silver.check_usage(usage, flags, subs))


@needs_raw
@needs_ref
def test_subscriptions_match_notebook(cleaned):
    subs = cleaned[0].copy()
    ref = pd.read_csv(REF / "subscriptions_clean.csv", parse_dates=["signup_date", "churn_date"])
    pd.testing.assert_frame_equal(subs.reset_index(drop=True)[ref.columns], ref, check_dtype=False)


@needs_raw
@needs_ref
def test_usage_matches_notebook(cleaned):
    _, usage, flags, _ = cleaned
    ref = pd.read_csv(REF / "usage_clean.csv", parse_dates=["month_start"])
    pd.testing.assert_frame_equal(usage[ref.columns].reset_index(drop=True), ref, check_dtype=False)
    rflags = pd.read_csv(REF / "usage_customer_flags.csv")
    pd.testing.assert_frame_equal(flags[rflags.columns].reset_index(drop=True), rflags, check_dtype=False)
