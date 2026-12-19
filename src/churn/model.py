"""Model training and evaluation, tracked in MLflow.

Four models are compared (simple logistic regression and XGBoost, each with subscription details only and with usage
added) using customer-grouped cross-validation, plus a forward-in-time test (learn from early snapshots, score later ones).
The XGBoost + usage model is refit on all labelled snapshots, logged, registered, and given the alias 'champion'.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import db
from .config import settings
from .features import CAT, USE, training_rows
from .thresholds import BAND_EDGES as _BAND_EDGES
from .thresholds import BAND_LABELS as _BAND_LABELS
from .thresholds import T

XGB_PARAMS = {"n_estimators": 250, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
              "n_jobs": 4, "verbosity": 0, "random_state": 0}
BAND_EDGES, BAND_LABELS = _BAND_EDGES, _BAND_LABELS     # from thresholds.toml
NICE = {"w3": "recent workouts (3-month avg)", "w_last": "workouts last month", "w_all": "workouts since signup", "trend": "usage trend",
        "cls3": "classes booked", "tix3": "support tickets", "zero3": "months with no workouts", "tenure_days": "days since signup",
        "plan_type": "plan type", "plan_tier": "plan tier", "acquisition_channel": "acquisition channel", "primary_device": "device",
        "age_group": "age group"}


def make_xgb() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(**XGB_PARAMS)


def make_logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


def design(L: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Model inputs. Categories become 0/1 columns (no ordering is implied)."""
    x_sub = pd.get_dummies(L[CAT + ["tenure_days"]], columns=CAT, drop_first=True).astype(float)
    x_all = pd.get_dummies(L[CAT + ["tenure_days"] + USE], columns=CAT, drop_first=True).astype(float)
    # the simple model cannot read empty cells, so "trend" is filled; this flag tells it which rows were filled
    x_all_lg = x_all.assign(trend_missing=x_all.trend.isna().astype(float))
    return {"sub": x_sub, "all": x_all, "all_lg": x_all_lg}


def cv_scores(make, X: pd.DataFrame, y: np.ndarray, grp: np.ndarray, fill: bool = False) -> np.ndarray:
    oof = np.zeros(len(X))
    for tr, te in GroupKFold(T.model.cv_folds).split(X, y, grp):                    # a customer is never in both train and test
        Xt, Xe = X.iloc[tr], X.iloc[te]
        if fill:
            med = Xt.median()
            Xt, Xe = Xt.fillna(med), Xe.fillna(med)
        oof[te] = make().fit(Xt, y[tr]).predict_proba(Xe)[:, 1]
    return oof


def forward_masks(L: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Test = the last three labelled month-ends; train = month-ends at least three months before them (no overlap)."""
    ends = np.sort(L.month_end.unique())
    test_ends = ends[-T.model.forward_test_months:]
    train_end = pd.Timestamp(test_ends[0]) - pd.offsets.MonthEnd(T.model.forward_gap_months)
    return (L.month_end <= train_end).values, L.month_end.isin(test_ends).values


def deciles(y: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "score": score})
    d["decile"] = pd.qcut(d.score.rank(method="first"), 10, labels=range(1, 11)).astype(int)
    out = d.groupby("decile").agg(predicted=("score", "mean"), actual=("y", "mean"), snapshots=("y", "size"), cancellers=("y", "sum")).reset_index()
    out["share_of_all_cancellers"] = out.cancellers / out.cancellers.sum()
    return out


def bands(y: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "score": score})
    d["band"] = pd.cut(d.score, BAND_EDGES, labels=BAND_LABELS, include_lowest=True)
    return d.groupby("band", observed=True).agg(snapshots=("y", "size"), predicted=("score", "mean"), actual=("y", "mean")).reset_index()


def base_of(col: str) -> str:
    for a in CAT:
        if col.startswith(a + "_"):
            return a
    return col


def shap_importance(model, X: pd.DataFrame) -> pd.DataFrame:
    sv = pd.DataFrame(shap.TreeExplainer(model).shap_values(X), columns=X.columns)
    imp = sv.abs().mean().groupby(base_of).sum().sort_values(ascending=False)
    return pd.DataFrame({"feature": imp.index, "label": [NICE[i] for i in imp.index], "importance": imp.values, "share": (imp / imp.sum()).values})


def evaluate(L: pd.DataFrame) -> dict:
    """All four models: grouped cross-validation and the forward-in-time test."""
    y, grp = L.y.values, L.customer_id.values
    X = design(L)
    mon, ann = (L.plan_type == "monthly").values, (L.plan_type == "annual").values
    specs = {
        "Logistic, subscription only": (make_logit, X["sub"], False),
        "Logistic, + usage": (make_logit, X["all_lg"], True),
        "XGBoost, subscription only": (make_xgb, X["sub"], False),
        "XGBoost, + usage": (make_xgb, X["all"], False),
    }
    oof = {k: cv_scores(m, x, y, grp, fill=f) for k, (m, x, f) in specs.items()}
    cv = {k: {"auc_all": roc_auc_score(y, v), "auc_monthly": roc_auc_score(y[mon], v[mon]), "auc_annual": roc_auc_score(y[ann], v[ann]),
              "pr_auc": average_precision_score(y, v)} for k, v in oof.items()}
    tr_m, te_m = forward_masks(L)
    fwd, fwd_scores = {}, {}
    for k, (m, x, f) in {**specs, "Logistic, + usage": (make_logit, X["all"], True)}.items():     # as in the notebook: median fill here
        Xt, Xe = x[tr_m], x[te_m]
        if f:
            med = Xt.median()
            Xt, Xe = Xt.fillna(med), Xe.fillna(med)
        s = m().fit(Xt, y[tr_m]).predict_proba(Xe)[:, 1]
        fwd[k] = {"forward_auc": roc_auc_score(y[te_m], s), "forward_pr_auc": average_precision_score(y[te_m], s)}
        fwd_scores[k] = s
    best = "XGBoost, + usage"
    return {"cv": cv, "forward": fwd, "oof_best": oof[best], "forward_best": fwd_scores[best], "tr_mask": tr_m, "te_mask": te_m,
            "design": X, "y": y}


def train(register: bool = True, as_of: pd.Timestamp | None = None, gate: bool = False) -> dict:
    """Run the comparison, refit the champion on all labelled snapshots, log everything to MLflow, and store the model card.

    With gate=True the new version only becomes the champion if its forward-in-time AUC is within promote_tolerance (thresholds.toml) of the current
    champion's; otherwise it is registered as 'challenger' and the app keeps using the old model.
    """
    s = settings()
    as_of = as_of or s.as_of
    snap = db.read_df("select * from gold.customer_snapshots order by customer_id, month_end")
    snap["month_end"] = pd.to_datetime(snap.month_end)
    L = training_rows(snap)
    ev = evaluate(L)
    y, X_all = ev["y"], ev["design"]["all"]
    final = make_xgb().fit(X_all, y)
    imp = shap_importance(final, X_all)
    cal_cv, band_cv = deciles(y, ev["oof_best"]), bands(y, ev["oof_best"])
    cal_fw, band_fw = deciles(y[ev["te_mask"]], ev["forward_best"]), bands(y[ev["te_mask"]], ev["forward_best"])
    trained_at = pd.Timestamp.now(tz="UTC")

    mlflow.set_tracking_uri(s.mlflow_uri)
    mlflow.set_experiment(s.mlflow_experiment)
    with mlflow.start_run(run_name=f"train-as-of-{as_of.date()}") as parent:
        mlflow.log_params({"as_of": str(as_of.date()), "horizon_days": s.horizon_days, "snapshots_used": len(L),
                           "customers_used": L.customer_id.nunique(), "base_rate": round(float(y.mean()), 4), "n_features": X_all.shape[1],
                           "cv": f"GroupKFold({T.model.cv_folds}) by customer", **{f"xgb_{k}": v for k, v in XGB_PARAMS.items()}})
        for name in ev["cv"]:                                                   # one child run per compared model
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_param("model", name)
                mlflow.log_metrics({k: float(v) for k, v in {**ev["cv"][name], **ev["forward"][name]}.items()})
        champ = {**ev["cv"]["XGBoost, + usage"], **ev["forward"]["XGBoost, + usage"]}
        mlflow.log_metrics({f"champion_{k}": float(v) for k, v in champ.items()})
        mlflow.log_metric("champion_forward_calibration_gap",
                          float(abs(cal_fw.predicted.mul(cal_fw.snapshots).sum() - cal_fw.actual.mul(cal_fw.snapshots).sum()) / cal_fw.snapshots.sum()))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for fname, frame in {"calibration_cv.csv": cal_cv, "bands_cv.csv": band_cv, "calibration_forward.csv": cal_fw,
                                 "bands_forward.csv": band_fw, "shap_importance.csv": imp}.items():
                frame.to_csv(tmp / fname, index=False)
                mlflow.log_artifact(str(tmp / fname), "evaluation")
            (tmp / "feature_columns.json").write_text(json.dumps(list(X_all.columns)))
            mlflow.log_artifact(str(tmp / "feature_columns.json"), "model_inputs")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.barh(imp.label[::-1], imp.importance[::-1], color="#257de0")
            ax.set_xlabel("average effect on the risk score (SHAP, log-odds)")
            ax.set_title("What moves the risk score most")
            plt.tight_layout()
            fig.savefig(tmp / "shap_importance.png", dpi=110)
            plt.close(fig)
            mlflow.log_artifact(str(tmp / "shap_importance.png"), "evaluation")
        sig = infer_signature(X_all.head(50), final.predict_proba(X_all.head(50))[:, 1])
        info = mlflow.xgboost.log_model(final, name="model", signature=sig, input_example=X_all.head(3),
                                        registered_model_name=s.model_name if register else None)
        version, promoted = None, True
        if register:
            client = MlflowClient()
            version = max(int(v.version) for v in client.search_model_versions(f"name='{s.model_name}'"))
            if gate and db.table_exists("gold", "model_card"):
                prev = json.loads(db.read_df("select metrics_json from gold.model_card order by trained_at desc limit 1").iloc[0, 0])
                promoted = champ["forward_auc"] >= prev["forward"]["XGBoost, + usage"]["forward_auc"] - T.model.promote_tolerance
            client.set_registered_model_alias(s.model_name, "champion" if promoted else "challenger", str(version))
            mlflow.set_tag("promoted", str(promoted))
        run_id = parent.info.run_id

    card = pd.DataFrame([{"run_id": run_id, "model_name": s.model_name, "model_version": version, "trained_at": trained_at,
                          "as_of": as_of, "snapshots_used": len(L), "customers_used": int(L.customer_id.nunique()),
                          "base_rate": float(y.mean()), "n_features": int(X_all.shape[1]), "params_json": json.dumps(XGB_PARAMS),
                          "metrics_json": json.dumps({"cv": ev["cv"], "forward": ev["forward"]}),
                          "forward_train_end": str(pd.Timestamp(L.month_end[ev["tr_mask"]].max()).date()),
                          "forward_test_start": str(pd.Timestamp(L.month_end[ev["te_mask"]].min()).date()),
                          "forward_test_end": str(pd.Timestamp(L.month_end[ev["te_mask"]].max()).date())}])
    if not promoted:                       # a challenger is kept in MLflow only; the app keeps showing the champion
        return {"run_id": run_id, "model_version": version, "promoted": False, "cv": ev["cv"], "forward": ev["forward"]}
    db.write_df(card, "gold", "model_card")
    for name, frame in {"model_calibration_cv": cal_cv, "model_bands_cv": band_cv, "model_calibration_forward": cal_fw,
                        "model_bands_forward": band_fw, "model_importance": imp}.items():
        db.write_df(frame.astype({c: "str" for c in frame.columns if str(frame[c].dtype) == "category"}), "gold", name)
    return {"run_id": run_id, "model_version": version, "promoted": True, "cv": ev["cv"], "forward": ev["forward"], "snapshots": len(L),
            "customers": int(L.customer_id.nunique()), "base_rate": float(y.mean()), "model_uri": info.model_uri}
