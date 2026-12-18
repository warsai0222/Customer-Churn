"""Gold features: one row per customer per month-end ("snapshot"), using only what was known at that date.

The label y is "cancels within the next 90 days". A snapshot is only labelled when its 90 days have finished inside the
data, so the most recent snapshots are kept (for scoring) but not used for learning.
"""
from __future__ import annotations

import pandas as pd

CAT = ["plan_type", "plan_tier", "acquisition_channel", "primary_device", "age_group"]
USE = ["w_last", "w3", "w_all", "trend", "cls3", "tix3", "zero3"]
SNAPSHOT_COLUMNS = ["customer_id", "month_end", "signup_date", "churn_date", "churn", *CAT, "usage_partial", "tenure_days",
                    "w_last", "w3", "w_prev3", "w_all", "trend", "cls3", "tix3", "zero3", "y", "labelled"]


def usage_features(usage: pd.DataFrame) -> pd.DataFrame:
    """Rolling usage summaries per customer-month. Every window looks backwards only (no peeking)."""
    u = usage.sort_values(["customer_id", "month_start"]).reset_index(drop=True).copy()
    u["month_end"] = u.month_start + pd.offsets.MonthEnd(0)
    g = u.groupby("customer_id")
    u["w_last"] = u.workouts_completed                                                              # workouts this month
    u["w3"] = g.workouts_completed.transform(lambda s: s.rolling(3, min_periods=1).mean())           # average of the last 3 months
    u["w_prev3"] = g.workouts_completed.transform(lambda s: s.shift(3).rolling(3, min_periods=3).mean())
    u["w_all"] = g.workouts_completed.transform(lambda s: s.expanding().mean())                      # average since signup
    u["trend"] = u.w3 - u.w_prev3                                                                    # recent vs the 3 months before
    u["cls3"] = g.classes_booked.transform(lambda s: s.rolling(3, min_periods=1).mean())
    u["tix3"] = g.support_tickets.transform(lambda s: s.rolling(3, min_periods=1).sum())
    u["zero3"] = g.workouts_completed.transform(lambda s: (s == 0).astype(float).rolling(3, min_periods=1).mean())
    return u


def build_snapshots(usage: pd.DataFrame, subs: pd.DataFrame, flags: pd.DataFrame, as_of: pd.Timestamp, horizon: int = 90) -> pd.DataFrame:
    """Every month-end at which a customer was still subscribed, with features and the 90-day label."""
    u = usage_features(usage)
    cust = subs[["customer_id", "signup_date", "churn_date", "churn", *CAT]].merge(flags[["customer_id", "usage_partial"]], on="customer_id")
    snap = u.merge(cust, on="customer_id")
    snap = snap[snap.churn_date.isna() | (snap.churn_date > snap.month_end)].copy()                 # still subscribed at the snapshot date
    snap["tenure_days"] = (snap.month_end - snap.signup_date).dt.days
    window_end = snap.month_end + pd.Timedelta(days=horizon)
    snap["y"] = ((snap.churn == 1) & (snap.churn_date <= window_end)).astype(int)
    snap["labelled"] = window_end <= as_of
    return snap[SNAPSHOT_COLUMNS].reset_index(drop=True)


def training_rows(snap: pd.DataFrame) -> pd.DataFrame:
    """Labelled snapshots, without the 'silent subscribers' (customers whose usage stops after the signup month).

    All silent subscribers are still subscribed, so a model would wrongly learn that 'no recent usage' is safe.
    """
    return snap[snap.labelled & ~snap.usage_partial].sort_values(["customer_id", "month_end"]).reset_index(drop=True)


def build(as_of: pd.Timestamp | None = None) -> dict:
    """Read silver, build the snapshots, write gold.customer_snapshots, and return the headline counts."""
    from . import db, silver
    from .config import settings

    s = settings()
    snap = build_snapshots(silver.read_usage(), silver.read_subscriptions(), silver.read_flags(), as_of or s.as_of, s.horizon_days)
    db.write_df(snap, "gold", "customer_snapshots")
    used = training_rows(snap)
    return {"snapshots": len(snap), "not_yet_labelled": int((~snap.labelled).sum()), "silent_rows": int(snap.usage_partial.sum()),
            "used_for_training": len(used), "customers": int(used.customer_id.nunique()), "base_rate": round(float(used.y.mean()), 4),
            "base_rate_annual": round(float(used[used.plan_type == "annual"].y.mean()), 4),
            "base_rate_monthly": round(float(used[used.plan_type == "monthly"].y.mean()), 4)}
