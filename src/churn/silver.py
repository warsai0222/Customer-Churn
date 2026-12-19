"""Silver layer: cleaned, typed, de-duplicated data with data-quality checks.

The cleaning rules are the ones developed and justified in the analysis notebook (sections 2 and 12-13):
text columns are standardised, missing cancel reasons become 'unknown', exact duplicate usage rows are dropped,
blank minutes are filled or flagged, and customers whose usage stops after the signup month are flagged ('usage_partial').
The cleaning functions are pure (frames in, frames out) so they can be tested without a database.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import bronze, db
from .config import settings
from .thresholds import T

TEXT_COLS = ["plan_type", "plan_tier", "acquisition_channel", "primary_device", "age_group", "churned", "cancel_reason"]
SUB_COLUMNS = ["customer_id", "signup_date", "plan_type", "plan_tier", "monthly_price", "acquisition_channel", "primary_device",
               "age_group", "churned", "churn_date", "cancel_reason", "churn", "plan", "tenure_days", "signup_month",
               "churn_month", "within_90d"]


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""
    critical: bool = True


def clean_subscriptions(raw: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    df = raw.copy()
    df["customer_id"] = df["customer_id"].astype("int64")
    df["monthly_price"] = df["monthly_price"].astype("float64")
    for c in TEXT_COLS:                                                   # 1) standardise text
        df[c] = df[c].str.strip().str.lower()
    missing_reason = (df["churned"] == "yes") & df["cancel_reason"].isna()  # 2) 'unknown' for churned customers only
    df.loc[missing_reason, "cancel_reason"] = "unknown"
    df["signup_date"] = pd.to_datetime(df["signup_date"])                 # 3) dates
    df["churn_date"] = pd.to_datetime(df["churn_date"])
    df["churn"] = (df["churned"] == "yes").astype(int)                    # 4) derived columns
    df["plan"] = df["plan_type"] + " " + df["plan_tier"]
    end = df["churn_date"].fillna(as_of)
    df["tenure_days"] = (end - df["signup_date"]).dt.days                 # censored at as_of if still subscribed
    df["signup_month"] = df["signup_date"].dt.to_period("M").astype(str)
    df["churn_month"] = df["churn_date"].dt.to_period("M").astype(str).replace("NaT", np.nan)
    df["within_90d"] = ((df["churn"] == 1) & (df["tenure_days"] <= 90)).astype(int)
    return df[SUB_COLUMNS]


def check_subscriptions(df: pd.DataFrame) -> list[Check]:
    price = df.groupby(["plan_type", "plan_tier"])["monthly_price"].nunique()
    return [
        Check("subscriptions: customer_id is unique", bool(df.customer_id.is_unique)),
        Check("subscriptions: no missing values in key text columns", bool(df[TEXT_COLS[:-1]].notna().all().all())),
        Check("subscriptions: churn_date present exactly for churned customers",
              bool(df.loc[df.churn == 1, "churn_date"].notna().all() and df.loc[df.churn == 0, "churn_date"].isna().all())),
        Check("subscriptions: cancel_reason present exactly for churned customers",
              bool(df.loc[df.churn == 1, "cancel_reason"].notna().all() and df.loc[df.churn == 0, "cancel_reason"].isna().all())),
        Check("subscriptions: tenure is never negative", bool((df.tenure_days >= 0).all())),
        Check("subscriptions: plan tiers are basic / plus / premium", set(df.plan_tier) == {"basic", "plus", "premium"}, str(sorted(df.plan_tier.unique()))),
        Check("subscriptions: one price per plan", bool((price == 1).all())),
    ]


def clean_usage(u_raw: pd.DataFrame, subs: pd.DataFrame, as_of: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (usage_clean, customer_flags, stats)."""
    u = u_raw.copy()
    for c in ["customer_id", "workouts_completed", "classes_booked", "support_tickets"]:
        u[c] = u[c].astype("int64")
    u["minutes_active"] = u["minutes_active"].astype("float64")
    n0 = len(u)
    u = u.drop_duplicates().reset_index(drop=True)                        # exact duplicate rows
    stats = {"usage_rows_in": n0, "exact_duplicates_dropped": n0 - len(u)}

    blank = u.minutes_active.isna()                                       # blank minutes
    known = u[~blank]
    rate = (known.minutes_active / known.workouts_completed.replace(0, np.nan)).dropna()
    u["minutes_missing"] = u.minutes_active.isna() & (u.workouts_completed > 0)
    u.loc[u.minutes_active.isna() & (u.workouts_completed == 0), "minutes_active"] = 0   # minutes is 0 exactly when workouts is 0
    cust_rate = (known.assign(r=known.minutes_active / known.workouts_completed.replace(0, np.nan)).groupby("customer_id").r.median())
    global_rate = rate.median()
    est_rate = u.customer_id.map(cust_rate).fillna(global_rate)
    u["minutes_est"] = u.minutes_active.fillna((u.workouts_completed * est_rate).round())

    u["month_start"] = pd.to_datetime(u.month + "-01")                    # months and missing customer-months
    sub = subs[["customer_id", "signup_date", "churn_date", "churn", "plan_type"]].copy()
    sub["first_m"] = sub.signup_date.dt.to_period("M")
    sub["last_m"] = sub.churn_date.dt.to_period("M").fillna(as_of.to_period("M"))
    sub["months_expected"] = (sub.last_m - sub.first_m).apply(lambda x: x.n) + 1
    pres = u.groupby("customer_id").agg(months_present=("month", "size"), first_usage=("month_start", "min"), last_usage=("month_start", "max"))
    flags = sub.merge(pres, left_on="customer_id", right_index=True, how="left")
    flags["months_missing"] = flags.months_expected - flags.months_present

    per_cust = u.groupby("customer_id").agg(avg_workouts=("workouts_completed", "mean"))   # heavy users: Q3 + 3*IQR fence
    q1, q3 = per_cust.avg_workouts.quantile([.25, .75])
    fence = q3 + T.cleaning.heavy_user_iqr_multiplier * (q3 - q1)
    heavy = per_cust[per_cust.avg_workouts > fence]

    flags["usage_partial"] = flags.months_missing > 0
    flags["heavy_user"] = flags.customer_id.isin(heavy.index)
    flags = flags[["customer_id", "months_expected", "months_present", "months_missing", "usage_partial", "heavy_user"]]
    out = (u[["customer_id", "month", "month_start", "workouts_completed", "minutes_active", "minutes_missing", "minutes_est",
              "classes_booked", "support_tickets"]].sort_values(["customer_id", "month_start"]).reset_index(drop=True))
    stats.update(minutes_blank_flagged=int(out.minutes_missing.sum()), usage_partial_customers=int(flags.usage_partial.sum()),
                 heavy_user_customers=int(flags.heavy_user.sum()), heavy_user_fence=float(fence), global_minutes_per_workout=float(global_rate))
    return out, flags, stats


def check_usage(out: pd.DataFrame, flags: pd.DataFrame, subs: pd.DataFrame) -> list[Check]:
    return [
        Check("usage: one row per customer-month", not out.duplicated(["customer_id", "month"]).any()),
        Check("usage: every customer exists in subscriptions", bool(out.customer_id.isin(subs.customer_id).all())),
        Check("usage: counts are never negative", bool((out[["workouts_completed", "classes_booked", "support_tickets", "minutes_est"]] >= 0).all().all())),
        Check("usage: minutes_est is never blank", bool(out.minutes_est.notna().all())),
        Check("usage: flags has one row per customer", bool(flags.customer_id.is_unique and len(flags) == len(subs))),
    ]


def build(as_of: pd.Timestamp | None = None) -> dict:
    """Read the latest bronze loads, clean them, run the checks, and write the silver tables."""
    as_of = as_of or settings().as_of
    subs = clean_subscriptions(bronze.latest_batch("subscriptions"), as_of)
    usage, flags, stats = clean_usage(bronze.latest_batch("usage"), subs, as_of)
    checks = check_subscriptions(subs) + check_usage(usage, flags, subs)
    failed = [c for c in checks if c.critical and not c.passed]
    log = pd.DataFrame([{"check_name": c.name, "passed": c.passed, "detail": c.detail, "run_at": pd.Timestamp.now(tz="UTC")} for c in checks])
    db.write_df(log, "silver", "dq_results")
    if failed:
        raise RuntimeError("data-quality checks failed: " + "; ".join(c.name for c in failed))
    db.write_df(subs, "silver", "subscriptions")
    db.write_df(usage, "silver", "usage_monthly")
    db.write_df(flags, "silver", "usage_customer_flags")
    return {"subscriptions": len(subs), "usage_monthly": len(usage), "usage_customer_flags": len(flags), "checks_passed": len(checks), **stats}


def read_subscriptions() -> pd.DataFrame:
    return db.read_df("select * from silver.subscriptions order by customer_id").astype({"customer_id": "int64"})


def read_usage() -> pd.DataFrame:
    return db.read_df("select * from silver.usage_monthly order by customer_id, month_start")


def read_flags() -> pd.DataFrame:
    return db.read_df("select * from silver.usage_customer_flags order by customer_id")
