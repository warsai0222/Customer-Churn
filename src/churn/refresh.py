"""Monthly refresh: new subscriptions + usage extracts in, updated scores and dashboard out.

Each upload is a full extract (all customers, all months so far), like the original files. The as-of date is the end of the latest
month of usage in the upload. Both files are checked in memory first, so a bad upload never touches the loaded data.
"""
from __future__ import annotations

import io
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import bronze, db, features, marts, scoring, silver
from .thresholds import BAND_LABELS

REQUIRED = {
    "subscriptions": ["customer_id", "signup_date", "plan_type", "plan_tier", "monthly_price", "acquisition_channel", "primary_device",
                      "age_group", "churned", "churn_date", "cancel_reason"],
    "usage": ["customer_id", "month", "workouts_completed", "minutes_active", "classes_booked", "support_tickets"],
}
Progress = Callable[[str, str], None]


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)
    as_of: pd.Timestamp | None = None

    @property
    def ok(self) -> bool:
        return not self.errors


def read_csv_bytes(data: bytes, name: str) -> pd.DataFrame:
    try:
        return pd.read_csv(io.BytesIO(data), dtype=str)
    except Exception as e:
        raise ValueError(f"{name}: could not be read as a CSV file ({type(e).__name__}).") from e


def current_as_of() -> pd.Timestamp | None:
    """The as-of date of the data currently loaded (the latest scoring run), or None before the first run."""
    try:
        if not db.table_exists("gold", "run_log"):
            return None
        r = db.read_df("select max(as_of) as a from gold.run_log")
        return None if r.a.isna().all() else pd.Timestamp(r.a.iloc[0])
    except Exception:  # noqa: BLE001  (database down: callers fall back to the configured date)
        return None


def validate(sub_raw: pd.DataFrame, usage_raw: pd.DataFrame, allow_older: bool = False) -> Report:
    """Everything that can be checked without touching the database."""
    rep = Report()
    for name, df in (("subscriptions", sub_raw), ("usage", usage_raw)):
        miss = [c for c in REQUIRED[name] if c not in df.columns]
        if miss:
            rep.errors.append(f"{name}: missing column(s) {', '.join(miss)}.")
        if df.empty:
            rep.errors.append(f"{name}: the file has no rows.")
    if rep.errors:
        return rep

    try:
        months = pd.to_datetime(usage_raw["month"].str.strip() + "-01", errors="raise")
    except (ValueError, TypeError):
        rep.errors.append("usage: the month column must look like 2026-01 (year-month).")
        return rep
    as_of = months.max() + pd.offsets.MonthEnd(0)
    rep.as_of = as_of
    rep.info["latest_usage_month"] = months.max().strftime("%Y-%m")

    try:
        subs = silver.clean_subscriptions(sub_raw, as_of)
        usage, flags, stats = silver.clean_usage(usage_raw, subs, as_of)
    except (ValueError, TypeError, KeyError) as e:
        rep.errors.append(f"The files could not be cleaned ({type(e).__name__}: {e}). Check the column formats against the originals.")
        return rep
    for c in silver.check_subscriptions(subs) + silver.check_usage(usage, flags, subs):
        if not c.passed:
            (rep.errors if c.critical else rep.warnings).append(f"{c.name}" + (f" ({c.detail})" if c.detail else ""))

    rep.info.update(customers=len(subs), still_subscribed=int((subs.churn == 0).sum()), usage_rows=len(usage),
                    duplicates_dropped=stats["exact_duplicates_dropped"], silent_subscribers=stats["usage_partial_customers"],
                    latest_signup=subs.signup_date.max().strftime("%Y-%m-%d"), as_of=as_of.strftime("%Y-%m-%d"))
    if subs.signup_date.max() > as_of:
        rep.errors.append("subscriptions: some customers signed up after the latest usage month. The two files look like different extracts.")

    prev = current_as_of()
    if prev is not None:
        rep.info["current_as_of"] = prev.strftime("%Y-%m-%d")
        if as_of < prev and not allow_older:
            rep.errors.append(f"These files end in {as_of:%B %Y}, but the dashboard already shows data to {prev:%B %Y}. "
                              "Upload the latest extract, or tick the box to replace newer data with an older extract.")
        elif as_of == prev:
            rep.warnings.append(f"Same month as the current data ({prev:%B %Y}). This will replace it.")
        if db.table_exists("silver", "subscriptions"):
            old = db.read_df("select count(*) as n from silver.subscriptions").n.iloc[0]
            rep.info["previous_customers"] = int(old)
            if len(subs) < old:
                rep.warnings.append(f"{old - len(subs):,} fewer customers than the current data ({len(subs):,} vs {old:,}). "
                                    "Each upload should be a full extract, not just the new rows.")
    if rep.info["still_subscribed"] == 0:
        rep.errors.append("subscriptions: no customer is still subscribed, so there is nothing to score.")
    return rep


def run(sub_bytes: bytes, usage_bytes: bytes, retrain: bool = False, allow_older: bool = False, progress: Progress | None = None) -> dict:
    """Validate, then bronze -> silver -> gold -> (train) -> score. Raises ValueError with the reasons if validation fails."""
    say = progress or (lambda step, msg: None)
    say("Checking the files", "Reading both files and running the data-quality checks before anything is loaded")
    sub_raw, usage_raw = read_csv_bytes(sub_bytes, "subscriptions"), read_csv_bytes(usage_bytes, "usage")
    rep = validate(sub_raw, usage_raw, allow_older)
    if not rep.ok:
        raise ValueError("; ".join(rep.errors))
    as_of = rep.as_of
    before = db.read_df("select * from gold.run_log order by ran_at desc limit 1") if db.table_exists("gold", "run_log") else pd.DataFrame()

    say("Bronze", "Storing the files exactly as received")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "subscriptions.csv").write_bytes(sub_bytes)
        (Path(tmp) / "usage.csv").write_bytes(usage_bytes)
        loaded = bronze.ingest(Path(tmp))
    say("Silver", "Cleaning, de-duplicating and checking the data")
    silver.build(as_of)
    say("Gold", "Building monthly snapshots and the customer table")
    gold = features.build(as_of)
    marts.build_customers()
    result: dict = {"as_of": as_of, "loaded": loaded, "report": rep, "snapshots": gold["snapshots"], "retrained": retrain,
                    "previous": None if before.empty else before.iloc[0].to_dict()}
    if retrain:
        say("Model", "Retraining and logging to MLflow, then promoting the new champion")
        from . import model
        t = model.train(as_of=as_of)
        result["train"] = {"model_version": t["model_version"], "cv_auc": t["cv"]["XGBoost, + usage"]["auc_all"],
                           "forward_auc": t["forward"]["XGBoost, + usage"]["forward_auc"]}
    say("Scoring", "Scoring every customer who is subscribed and choosing a suggested action")
    result["score"] = scoring.run(as_of, source="upload")
    say("Done", f"The dashboard now shows data to {as_of:%d %B %Y}")
    return result


def movers(top: int = 10) -> dict[str, pd.DataFrame]:
    """Compare the latest scores with the previous month's: biggest risers, and customers newly in the highest band."""
    if not db.table_exists("gold", "score_history"):
        return {}
    dates = db.read_df("select distinct as_of from gold.score_history order by as_of desc limit 2").as_of.tolist()
    if len(dates) < 2:
        return {}
    cur = db.read_df("select * from gold.score_history where as_of = :a", a=dates[0]).set_index("customer_id")
    old = db.read_df("select * from gold.score_history where as_of = :a", a=dates[1]).set_index("customer_id")
    both = cur.join(old, lsuffix="_now", rsuffix="_before", how="inner").dropna(subset=["risk_score_now", "risk_score_before"])
    both["change"] = both.risk_score_now - both.risk_score_before
    top_band = BAND_LABELS[-1]
    newly = both[(both.risk_band_now == top_band) & (both.risk_band_before != top_band)].sort_values("risk_score_now", ascending=False)
    risers = both.sort_values("change", ascending=False)
    cols = ["risk_score_before", "risk_score_now", "change", "situation_now"]
    return {"newly_highest": newly[cols].head(top).reset_index(), "risers": risers[cols].head(top).reset_index(),
            "new_customers": pd.DataFrame({"n": [int((~cur.index.isin(old.index)).sum())]}), "dates": pd.DataFrame({"as_of": dates})}
