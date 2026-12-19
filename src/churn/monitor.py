"""Model monitoring: is the data the model sees today still like the data it learned from, and is it still right?

Runs in the background (never shown in the app). Each run compares the customers being scored now with the customers the
champion model was trained on, checks the predictions whose 90 days have since finished, decides whether a retrain is
due, and records everything in `gold.monitor_log`, `gold.drift_features` and an MLflow experiment.

PSI (population stability index) measures how much a distribution has shifted: under 0.10 stable, 0.10-0.25 worth watching,
over 0.25 a real shift. These are the conventional cut-offs.
"""
from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import db
from .config import settings
from .features import CAT, USE, training_rows
from .thresholds import T

NUMERIC = ["tenure_days", *USE]
PSI_WATCH, PSI_DRIFT = T.monitoring.psi_watch, T.monitoring.psi_drift      # all from thresholds.toml
MAX_MODEL_AGE_DAYS = T.monitoring.max_model_age_days
MIN_MATURED = T.monitoring.min_matured            # matured predictions needed before realised accuracy is trusted
AUC_DROP, CAL_GAP = T.monitoring.auc_drop, T.monitoring.calibration_gap
FEATURES_DRIFTED_TO_RETRAIN = T.monitoring.drifted_features_to_retrain
AGEING = {"tenure_days"}      # grows by itself as the customer base matures, so it is reported but never counted as drift
NEEDS_HISTORY = {"trend"}     # empty for customers under 6 months old; compare only where it exists


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10, missing_bin: bool = True) -> float:
    """PSI with bins cut at the reference deciles. Missing values form their own bin unless missing_bin is False."""
    edges = np.unique(np.nanquantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                                   # (almost) constant in training
        edges = np.array([-np.inf, float(ref.min()), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf

    def share(s: pd.Series) -> np.ndarray:
        cnt = np.histogram(s.dropna(), bins=edges)[0].astype(float)
        if missing_bin:
            cnt = np.append(cnt, s.isna().sum())
        return cnt / max(cnt.sum(), 1)
    return _psi(share(ref), share(cur))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.dropna()) | set(cur.dropna()))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(r, c)


def _psi(r: np.ndarray, c: np.ndarray, eps: float = 1e-4) -> float:
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status_of(psi: float) -> str:
    return "drift" if psi >= PSI_DRIFT else "watch" if psi >= PSI_WATCH else "stable"


def decide(*, score_psi: float, n_drifted: int, n_watch: int, realised_auc: float | None, trained_auc: float | None,
           calibration_gap: float | None, n_matured: int, model_age_days: float) -> tuple[str, list[str]]:
    """Returns ('ok' | 'watch' | 'retrain', the reasons). Pure function so the rules are easy to test and to change."""
    why: list[str] = []
    if score_psi >= PSI_DRIFT:
        why.append(f"the spread of risk scores has shifted (PSI {score_psi:.2f})")
    if n_drifted >= FEATURES_DRIFTED_TO_RETRAIN:
        why.append(f"{n_drifted} inputs have drifted")
    if n_matured >= MIN_MATURED and realised_auc is not None and trained_auc is not None and realised_auc < trained_auc - AUC_DROP:
        why.append(f"AUC on finished predictions is {realised_auc:.3f}, down from {trained_auc:.3f}")
    if n_matured >= MIN_MATURED and calibration_gap is not None and calibration_gap >= CAL_GAP:
        why.append(f"predicted and actual cancellation rates differ by {calibration_gap:.1%}")
    if model_age_days > MAX_MODEL_AGE_DAYS:
        why.append(f"the model is {model_age_days:.0f} days old")
    if why:
        return "retrain", why
    soft = []
    if score_psi >= PSI_WATCH:
        soft.append(f"risk scores are moving (PSI {score_psi:.2f})")
    if n_drifted or n_watch:
        soft.append(f"{n_drifted + n_watch} inputs are shifting")
    return ("watch", soft) if soft else ("ok", [])


def _design(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.get_dummies(df[CAT + NUMERIC], columns=CAT, drop_first=True).astype(float).reindex(columns=cols, fill_value=0)


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = [{"feature": c, "kind": "numeric", "psi": psi_numeric(ref[c], cur[c], missing_bin=c not in NEEDS_HISTORY)} for c in NUMERIC]
    rows += [{"feature": c, "kind": "category", "psi": psi_categorical(ref[c], cur[c])} for c in CAT]
    out = pd.DataFrame(rows)
    out["status"] = out.psi.map(status_of)
    out.loc[out.feature.isin(AGEING) & (out.status != "stable"), "status"] = "ageing"
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def realised_performance(snap: pd.DataFrame) -> dict:
    """Predictions made in earlier months whose 90 days are now over: how right were they?"""
    out = {"n_matured": 0, "realised_auc": None, "calibration_gap": None, "months": 0}
    if not db.table_exists("gold", "score_history"):
        return out
    hist = db.read_df("select customer_id, risk_score, as_of from gold.score_history where risk_score is not null")
    hist["as_of"] = pd.to_datetime(hist.as_of)
    lab = snap[snap.labelled & ~snap.usage_partial][["customer_id", "month_end", "y"]]
    j = hist.merge(lab, left_on=["customer_id", "as_of"], right_on=["customer_id", "month_end"])
    out["n_matured"], out["months"] = len(j), int(j.as_of.nunique())
    if len(j) and j.y.nunique() == 2:
        out["realised_auc"] = float(roc_auc_score(j.y, j.risk_score))
    if len(j):
        out["calibration_gap"] = float(abs(j.risk_score.mean() - j.y.mean()))
    return out


def run(as_of: pd.Timestamp | None = None, retrain_if_needed: bool = False) -> dict:
    from .scoring import load_champion

    s = settings()
    as_of = as_of or s.as_of
    snap = db.read_df("select * from gold.customer_snapshots order by customer_id, month_end")
    for c in ("month_end", "signup_date", "churn_date"):
        snap[c] = pd.to_datetime(snap[c])
    card = db.read_df("select * from gold.model_card order by trained_at desc limit 1").iloc[0]
    trained_at = pd.Timestamp(card.trained_at)
    trained_auc = json.loads(card.metrics_json)["forward"]["XGBoost, + usage"]["forward_auc"]

    ref = training_rows(snap[snap.month_end <= pd.Timestamp(card.as_of)])              # what the champion learned from
    cur = snap[(snap.month_end == as_of) & ~snap.usage_partial].reset_index(drop=True)  # who is being scored now
    if cur.empty:
        raise ValueError(f"No customers to compare at {as_of.date()}; run the pipeline first.")
    feats = feature_drift(ref, cur)

    model = load_champion()
    cols = list(model.get_booster().feature_names)
    s_ref, s_cur = model.predict_proba(_design(ref, cols))[:, 1], model.predict_proba(_design(cur, cols))[:, 1]
    score_psi = psi_numeric(pd.Series(s_ref), pd.Series(s_cur))
    perf = realised_performance(snap)
    age = (pd.Timestamp.now(tz="UTC") - (trained_at if trained_at.tzinfo else trained_at.tz_localize("UTC"))).days

    decision, why = decide(score_psi=score_psi, n_drifted=int((feats.status == "drift").sum()), n_watch=int((feats.status == "watch").sum()),
                           realised_auc=perf["realised_auc"], trained_auc=trained_auc, calibration_gap=perf["calibration_gap"],
                           n_matured=perf["n_matured"], model_age_days=age)

    action = "none"
    if decision == "retrain" and retrain_if_needed:
        from . import model as M
        from . import scoring
        t = M.train(as_of=as_of, gate=True)
        if t["promoted"]:
            scoring.run(as_of, source="retrain")
            action = f"retrained; version {t['model_version']} is the new champion"
        else:
            action = f"retrained; version {t['model_version']} kept as challenger (not better than the champion)"

    log = pd.DataFrame([{"as_of": as_of, "ran_at": pd.Timestamp.now(tz="UTC"), "model_version": int(card.model_version) if pd.notna(card.model_version) else None,
                         "model_age_days": age, "score_psi": score_psi, "features_drifted": int((feats.status == "drift").sum()),
                         "features_watch": int((feats.status == "watch").sum()), "matured_predictions": perf["n_matured"],
                         "realised_auc": perf["realised_auc"], "trained_forward_auc": trained_auc, "calibration_gap": perf["calibration_gap"],
                         "decision": decision, "reasons": "; ".join(why), "action": action}])
    db.write_df(log, "gold", "monitor_log", if_exists="append")
    if db.table_exists("gold", "drift_features"):
        db.execute("delete from gold.drift_features where as_of = :a", a=as_of)
    db.write_df(feats.assign(as_of=as_of), "gold", "drift_features", if_exists="append")

    mlflow.set_tracking_uri(s.mlflow_uri)
    mlflow.set_experiment("churn-monitoring")
    with mlflow.start_run(run_name=f"monitor-as-of-{as_of.date()}"):
        mlflow.set_tags({"decision": decision, "action": action})
        mlflow.log_metrics({"score_psi": score_psi, "features_drifted": int((feats.status == "drift").sum()), "model_age_days": float(age),
                            "matured_predictions": perf["n_matured"],
                            **{f"psi_{r.feature}": float(r.psi) for r in feats.itertuples()},
                            **({"realised_auc": perf["realised_auc"]} if perf["realised_auc"] is not None else {})})
    return {"as_of": str(as_of.date()), "decision": decision, "reasons": why, "action": action, "score_psi": round(score_psi, 3),
            "features_drifted": int((feats.status == "drift").sum()), "top_drift": feats.head(5)[["feature", "psi", "status"]].round(3).to_dict("records"),
            "matured_predictions": perf["n_matured"], "realised_auc": perf["realised_auc"], "model_age_days": age}
