"""Gold marts that are not model outputs: one row per customer for the Overview page."""
from __future__ import annotations

from . import db, silver

COLUMNS = ["customer_id", "signup_date", "plan_type", "plan_tier", "monthly_price", "acquisition_channel", "primary_device",
           "age_group", "churn", "churn_date", "cancel_reason", "tenure_days"]


def build_customers() -> dict:
    subs = silver.read_subscriptions()
    out = subs[COLUMNS].copy()
    db.write_df(out, "gold", "customers")
    return {"customers_total": len(out), "customers_churned": int(out.churn.sum())}
