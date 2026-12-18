"""Model: how the risk score was built and how well it works. Reads the model card written by `make train` (gold only)."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts
import common as C

T = C.model_tables()
C.section("Model · how the risk score was built and how well it works")
if "model_card" not in T or T["model_card"].empty:
    st.info("No model has been trained yet. Run `make train` (with `make mlflow` running) and refresh.")
    st.stop()

card = T["model_card"].sort_values("trained_at").iloc[-1]
metrics = json.loads(card.metrics_json)
champ_cv, champ_fw = metrics["cv"]["XGBoost, + usage"], metrics["forward"]["XGBoost, + usage"]

C.cards([
    C.card("Model", text=f"<b>{C.e(card.model_name)}</b>", note=f"version {C.e(card.model_version)} · alias <b>champion</b> · trained {C.e(str(card.trained_at)[:16])} UTC"),
    C.card("Cross-validated AUC", C.e(f"{champ_cv['auc_all']:.3f}"), f"PR-AUC {champ_cv['pr_auc']:.3f}. Five folds; a customer is never in both train and test."),
    C.card("Forward-in-time AUC", C.e(f"{champ_fw['forward_auc']:.3f}"),
           f"Trained on snapshots to {C.e(card.forward_train_end)}, tested on {C.e(card.forward_test_start)} to {C.e(card.forward_test_end)}."),
    C.card("Training data", C.e(f"{int(card.snapshots_used):,}"), f"month-end snapshots from {int(card.customers_used):,} customers · {card.base_rate:.1%} cancelled within 90 days"),
])

with st.container(border=True):
    st.subheader("Four models compared")
    C.sub("Subscription details alone are weak. Adding recent usage helps a lot, and a gradient-boosted model (XGBoost) beats logistic regression. AUC: 0.5 is a coin flip, 1.0 is perfect.")
    rows = []
    for name, cv in metrics["cv"].items():
        rows.append({"Model": name, "AUC (all)": cv["auc_all"], "AUC monthly": cv["auc_monthly"], "AUC annual": cv["auc_annual"], "PR-AUC": cv["pr_auc"],
                     "Forward AUC": metrics["forward"][name]["forward_auc"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("AUC (all)", "AUC monthly", "AUC annual", "PR-AUC", "Forward AUC")})


def calib(df: pd.DataFrame, title: str, key: str) -> None:
    fig = go.Figure([
        go.Scatter(x=df.predicted, y=df.actual, mode="lines+markers", name="Actual vs predicted", line=dict(color=C.C0, width=2),
                   marker=dict(size=8, color=C.C0), hovertext=[f"<b>Decile {int(x.decile)}</b><br>Predicted {x.predicted:.1%}<br>Actual {x.actual:.1%}<br>{int(x.snapshots):,} snapshots"
                                                               for x in df.itertuples()], hoverinfo="text"),
        go.Scatter(x=[0, df.predicted.max()], y=[0, df.predicted.max()], mode="lines", name="Perfect calibration", line=dict(color=C.REF, dash="dash"), hoverinfo="skip")])
    charts._base(fig, 340, mb=50, mt=30).update_layout(title=dict(text=title, font=dict(size=13), x=0), legend=dict(orientation="h", y=-0.3, x=0))
    fig.update_xaxes(title="Predicted risk", tickformat=".0%").update_yaxes(title="Share who actually cancelled", tickformat=".0%")
    st.plotly_chart(fig, width="stretch", key=key)


with st.container(border=True):
    st.subheader("Are the scores honest?")
    C.sub("Customers are sorted into ten equal groups by score. If the model is well calibrated, the share who actually cancelled sits on the dashed line. "
          "On the later months the top groups run a little high, so the expected-cancellations total is a rough upper guide.")
    a, b_ = st.columns(2)
    with a:
        calib(T["model_calibration_cv"], "Cross-validation", "cal_cv")
    with b_:
        calib(T["model_calibration_forward"], "Forward in time (later months)", "cal_fw")
    a, b_ = st.columns(2)
    for col, key, ttl in ((a, "model_bands_cv", "Risk bands, cross-validation"), (b_, "model_bands_forward", "Risk bands, forward in time")):
        col.markdown(f"**{ttl}**")
        col.dataframe(T[key], hide_index=True, width="stretch",
                      column_config={"band": "Band", "snapshots": st.column_config.NumberColumn("Snapshots"),
                                     "predicted": st.column_config.NumberColumn("Predicted", format="percent"), "actual": st.column_config.NumberColumn("Actual", format="percent")})

with st.container(border=True):
    st.subheader("What moves the risk score most")
    C.sub("Average effect of each input on the score (SHAP), with a customer's plan and how they joined grouped with the usage signals.")
    imp = T["model_importance"].sort_values("importance")
    fig = go.Figure(go.Bar(y=imp.label, x=imp.share, orientation="h", marker_color=C.C0,
                           hovertext=[f"<b>{x.label}</b><br>{x.share:.0%} of the total effect" for x in imp.itertuples()], hoverinfo="text",
                           text=[f"{s:.0%}" for s in imp.share], textposition="outside", cliponaxis=False))
    charts._base(fig, 80 + 34 * len(imp), legend=False, ml=10, mr=50).update_xaxes(tickformat=".0%", showgrid=False)
    st.plotly_chart(fig.update_yaxes(automargin=True, showgrid=False), width="stretch", key="imp")

with st.container(border=True):
    st.subheader("Experiment tracking")
    st.markdown(f"Every training run, its metrics, the calibration tables, the SHAP plot and the registered model are tracked in MLflow. "
                f"Run id `{card.run_id}`. Open the MLflow UI at {C.S.mlflow_uri} (start it with `make mlflow`).")
    with st.expander("Model settings"):
        st.json(json.loads(card.params_json))
