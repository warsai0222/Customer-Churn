"""Scoring and next-best-action: who is at risk, why, and what a customer-success manager should do.

Loads the registered 'champion' model from MLflow, scores everyone subscribed at the as-of date, adds the top reasons
(SHAP, only shown when true for that customer), assigns a situation, and writes the gold tables the app reads.
"""
from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
import shap

from . import db, silver
from .config import settings
from .features import CAT, USE, training_rows, usage_features
from .model import BAND_EDGES, BAND_LABELS, base_of
from .playbook import PLAY
from .thresholds import T

GROUP = {"w3": "usage", "w_last": "usage", "w_all": "usage", "zero3": "usage", "trend": "trend", "cls3": "classes", "tix3": "tickets",
         "tenure_days": "tenure", "plan_type": "plan", "plan_tier": "tier", "acquisition_channel": "channel", "primary_device": "device",
         "age_group": "age"}


def load_champion():
    s = settings()
    mlflow.set_tracking_uri(s.mlflow_uri)
    return mlflow.xgboost.load_model(f"models:/{s.model_name}@champion")


def situation(d: pd.DataFrame) -> np.ndarray:
    ann = (d.plan_type == "annual").values
    mon = ~ann
    t, w3, tr = d.tenure_days.values, d.w3.values, d.trend.values
    low = (w3 < T.situations.low_usage_per_month) | ((tr < -T.situations.falling_drop) & (w3 < T.situations.falling_but_under))  # low usage, or falling and not high
    s = np.full(len(d), "stable", dtype=object)
    s[mon & (t < T.situations.early_days)] = "early"
    s[low] = "disengaged"
    renew = ann & (t >= T.situations.renewal_start_days) & (t < T.situations.renewal_end_days)                              # the weeks before the first renewal at day 365
    s[renew & low] = "renewal_low"
    s[renew & ~low] = "renewal_ok"
    s[ann & (t >= T.situations.renewal_end_days) & ~low] = "renewed"                           # already renewed once
    return s


def _why(r, grp):
    """A reason is only shown when it is true for that customer. Tier, device and age are left out: weak and not actionable."""
    if grp == "usage" and r.w3 < T.reasons.low_usage_under:
        return f"Low usage ({r.w3:.1f} workouts a month recently)"
    if grp == "trend" and pd.notna(r.trend) and r.trend < 0:
        return "Usage has been falling"
    if grp == "classes" and r.cls3 < T.reasons.classes_under:
        return "No classes booked recently"
    if grp == "tickets" and r.tix3 > 0:
        return "Recent support tickets"
    if grp == "tenure":
        if r.plan_type == "annual":
            return "Approaching annual renewal" if r.tenure_days >= T.reasons.approaching_renewal_days else "Mid-way through an annual plan"
        return "Early in the plan (first 3 months)" if r.tenure_days < T.situations.early_days else "Monthly plan, past the first 3 months"
    if grp == "plan":
        return "Monthly plan, can leave at any time" if r.plan_type == "monthly" else None
    if grp == "channel":
        return f"Joined via {r.acquisition_channel.replace('_', ' ')}"
    return None


def score_customers(snap: pd.DataFrame, subs: pd.DataFrame, flags: pd.DataFrame, model, as_of: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (scored customers with reasons, silent subscribers needing review)."""
    cur = snap[(snap.month_end == as_of) & ~snap.usage_partial].reset_index(drop=True)
    cols = list(model.get_booster().feature_names)
    Xc = pd.get_dummies(cur[CAT + ["tenure_days"] + USE], columns=CAT, drop_first=True).astype(float).reindex(columns=cols, fill_value=0)
    cur["risk_score"] = model.predict_proba(Xc)[:, 1]
    svc = pd.DataFrame(shap.TreeExplainer(model).shap_values(Xc), columns=Xc.columns)
    sg = svc.T.groupby(lambda c: GROUP[base_of(c)]).sum().T            # SHAP summed within each kind of reason
    reasons = [[], [], []]
    for i, r in cur.iterrows():
        order = sg.loc[i].sort_values(ascending=False)
        texts = [t for t in (_why(r, g) for g, v in order.items() if v > 0) if t][:3]
        for j in range(3):
            reasons[j].append(texts[j] if j < len(texts) else "")
    for j in range(3):
        cur[f"reason_{j + 1}"] = reasons[j]
    cur["risk_band"] = pd.cut(cur.risk_score, BAND_EDGES, labels=BAND_LABELS, include_lowest=True).astype(str)
    cur["status"] = "scored"

    silent = subs[subs.customer_id.isin(flags[flags.usage_partial].customer_id) & subs.churn_date.isna()][
        ["customer_id", "plan_type", "plan_tier", "acquisition_channel", "signup_date"]].copy()
    silent["tenure_days"] = (as_of - silent.signup_date).dt.days
    silent["status"] = "needs review: no usage recorded since signup month"
    silent["risk_band"] = "not scored"
    return cur, silent


def build_actions(cur: pd.DataFrame, silent: pd.DataFrame, evidence: pd.DataFrame) -> pd.DataFrame:
    """Situation, flags, evidence rates and reasons for everyone subscribed at the as-of date."""
    c = cur.copy()
    c["situation"] = situation(c)
    c["flag_tickets"] = (c.tix3 >= T.flags.tickets_3m).astype(int)
    c["flag_promo"] = ((c.plan_type == "monthly") & (c.acquisition_channel == "promo_offer")).astype(int)
    c["risk_pct"] = c.risk_score.rank(pct=True).round(3)                 # share of scored customers with a lower or equal score
    c["situation_rate"] = c.situation.map(evidence["mean"]).round(3)
    c["situation_n"] = c.situation.map(evidence["size"])
    c["signup_month"] = c.signup_date.dt.strftime("%Y-%m")
    keep = ["customer_id", "plan_type", "plan_tier", "acquisition_channel", "signup_month", "tenure_days", "w3", "w_all", "trend", "cls3",
            "tix3", "risk_score", "risk_band", "risk_pct", "situation", "situation_rate", "situation_n", "flag_tickets", "flag_promo",
            "reason_1", "reason_2", "reason_3", "status"]
    acts = c[keep].rename(columns={"w3": "workouts_recent", "w_all": "workouts_since_signup", "cls3": "classes_recent", "tix3": "tickets_3m"}).round(3)
    s2 = silent.copy()
    s2["signup_month"] = s2.signup_date.dt.strftime("%Y-%m")
    s2 = s2.assign(situation="review", flag_tickets=0, flag_promo=0, situation_rate=np.nan, situation_n=np.nan)[
        ["customer_id", "plan_type", "plan_tier", "acquisition_channel", "signup_month", "tenure_days", "risk_band", "situation",
         "situation_rate", "situation_n", "flag_tickets", "flag_promo", "status"]]
    for k in ("reason_1", "reason_2", "reason_3"):                       # reason wording agrees with the day-240 renewal rule
        m = (acts[k] == "Mid-way through an annual plan") & (acts.tenure_days >= T.situations.renewal_start_days)
        acts.loc[m, k] = "Approaching annual renewal"
    acts = pd.concat([acts, s2], ignore_index=True)
    assert acts.customer_id.is_unique
    return acts


def usage_export(usage: pd.DataFrame, subs: pd.DataFrame, flags: pd.DataFrame, customers: pd.Series, as_of: pd.Timestamp) -> pd.DataFrame:
    """Monthly usage for the last 12 months with the typical customer on the same plan at the same stage of life."""
    uu = usage_features(usage)[["customer_id", "month_start", "workouts_completed", "classes_booked", "support_tickets"]]
    uu = uu.merge(subs[["customer_id", "signup_date", "plan_type"]], on="customer_id").merge(flags[["customer_id", "usage_partial"]], on="customer_id")
    uu["life_month"] = (uu.month_start.dt.year - uu.signup_date.dt.year) * 12 + uu.month_start.dt.month - uu.signup_date.dt.month
    peer = uu[~uu.usage_partial].groupby(["plan_type", "life_month"]).workouts_completed.median().rename("peer_workouts").reset_index()
    uu = uu.merge(peer, on=["plan_type", "life_month"], how="left")
    first = (as_of - pd.offsets.MonthEnd(0)).replace(day=1) - pd.DateOffset(months=11)
    use = uu[uu.customer_id.isin(customers) & (uu.month_start >= first)].copy()
    use["month"] = use.month_start.dt.strftime("%Y-%m")
    return use[["customer_id", "month", "life_month", "workouts_completed", "classes_booked", "support_tickets", "peer_workouts"]].rename(
        columns={"workouts_completed": "workouts", "classes_booked": "classes", "support_tickets": "tickets"})


def _log_run(acts: pd.DataFrame, sc: pd.DataFrame, as_of: pd.Timestamp, source: str, version: int | None) -> None:
    """One row per scoring run, and each month's scores kept so the app can show who moved."""
    log = pd.DataFrame([{"as_of": as_of, "ran_at": pd.Timestamp.now(tz="UTC"), "source": source, "model_version": version,
                         "subscribed": len(acts), "scored": len(sc), "needs_review": len(acts) - len(sc),
                         "expected_cancellations": float(sc.risk_score.sum()), "highest_band": int((sc.risk_band == BAND_LABELS[-1]).sum())}])
    db.write_df(log, "gold", "run_log", if_exists="append")
    if db.table_exists("gold", "score_history"):
        db.execute("delete from gold.score_history where as_of = :a", a=as_of)
    hist = acts[["customer_id", "risk_score", "risk_band", "situation"]].assign(as_of=as_of)
    db.write_df(hist, "gold", "score_history", if_exists="append")


def champion_version() -> int | None:
    from mlflow.tracking import MlflowClient
    try:
        return int(MlflowClient().get_model_version_by_alias(settings().model_name, "champion").version)
    except Exception:  # noqa: BLE001  (version is informational only)
        return None


def run(as_of: pd.Timestamp | None = None, source: str = "pipeline") -> dict:
    s = settings()
    as_of = as_of or s.as_of
    snap = db.read_df("select * from gold.customer_snapshots order by customer_id, month_end")
    for c in ("month_end", "signup_date", "churn_date"):
        snap[c] = pd.to_datetime(snap[c])
    subs, usage, flags = silver.read_subscriptions(), silver.read_usage(), silver.read_flags()
    model = load_champion()
    cur, silent = score_customers(snap, subs, flags, model, as_of)

    L = training_rows(snap)
    Lh = L.assign(situation=situation(L))
    evidence = Lh.groupby("situation").y.agg(["mean", "size"])
    acts = build_actions(cur, silent, evidence)
    assert len(acts) == int((subs.churn == 0).sum()) if as_of >= subs.signup_date.max() else True

    scores = acts[["customer_id", "plan_type", "plan_tier", "acquisition_channel", "tenure_days", "risk_score", "risk_band",
                   "reason_1", "reason_2", "reason_3", "status"]].copy()
    scores["scored_at"] = pd.Timestamp.now(tz="UTC")
    scores["as_of"] = as_of
    use = usage_export(usage, subs, flags, acts.customer_id, as_of)
    base = float(Lh.y.mean())
    ev = evidence.rename(columns={"mean": "cancel_90d", "size": "snapshots"}).reset_index()
    ev["customers"] = ev.situation.map(Lh.groupby("situation").customer_id.nunique())
    ev["vs_all"] = ev.cancel_90d / base

    db.write_df(scores, "gold", "customer_risk_scores")
    db.write_df(acts, "gold", "customer_actions")
    db.write_df(pd.DataFrame(PLAY), "gold", "action_playbook")
    db.write_df(use, "gold", "customer_usage_monthly")
    db.write_df(ev, "gold", "situation_evidence")
    sc = acts[acts.status == "scored"]
    _log_run(acts, sc, as_of, source, champion_version())
    return {"subscribed": len(acts), "scored": len(sc), "needs_review": int((acts.situation == "review").sum()),
            "expected_cancellations": round(float(sc.risk_score.sum()), 1), "bands": sc.risk_band.value_counts().reindex(BAND_LABELS).to_dict(),
            "situations": acts.situation.value_counts().to_dict(), "flag_tickets": int(acts.flag_tickets.sum()),
            "flag_promo": int(acts.flag_promo.sum()), "usage_rows": len(use)}
