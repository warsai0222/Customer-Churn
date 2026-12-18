"""Monthly update: upload the new subscriptions + usage extracts, re-run the pipeline, and see what changed."""
import urllib.request

import pandas as pd
import streamlit as st

import common as C
from churn import db, refresh


@st.cache_data(show_spinner=False)
def _validate(sub_bytes: bytes, usage_bytes: bytes, allow_older: bool):
    try:
        return refresh.validate(refresh.read_csv_bytes(sub_bytes, "subscriptions"), refresh.read_csv_bytes(usage_bytes, "usage"), allow_older)
    except ValueError as e:
        rep = refresh.Report()
        rep.errors.append(str(e))
        return rep


def _mlflow_up() -> bool:
    try:
        urllib.request.urlopen(f"{C.S.mlflow_uri}/health", timeout=1)  # noqa: S310  (local tracking server)
        return True
    except OSError:
        return False


def _run_history() -> pd.DataFrame:
    if not db.table_exists("gold", "run_log"):
        return pd.DataFrame()
    return db.read_df("select * from gold.run_log order by ran_at desc limit 12")


C.section("Monthly update · load a new extract and refresh every score")
cur = C.as_of()
hist = _run_history()
last = hist.iloc[0] if len(hist) else None
C.cards([
    C.card("Dashboard shows data to", C.e(C.dfmt(cur)), "Set by the latest month of usage in the last upload."),
    C.card("Last refresh", C.e(f"{last.ran_at:%d %b %Y}") if last is not None else "—",
           f"{C.e(last.source)} · scored with model version {C.e(last.model_version)}" if last is not None else "No run recorded yet."),
    C.card("Customers scored", C.e(f"{int(last.scored):,}") if last is not None else "—",
           f"About {last.expected_cancellations:.0f} expected to cancel over the next 90 days." if last is not None else ""),
])
st.write("")
with st.container(border=True):
    st.subheader("1 · Upload the new extract")
    C.sub("Each month, upload the two refreshed files. Each is a <b>full extract</b> (every customer, every month so far), the same layout as the originals, not just the new rows. "
          "The new data date is taken from the latest month of usage.")
    with st.expander("Required columns"):
        for name, cols in refresh.REQUIRED.items():
            st.markdown(f"**{name}.csv**: `{', '.join(cols)}`")
    a, b_ = st.columns(2)
    f_sub = a.file_uploader("subscriptions.csv", type="csv", key="up_sub")
    f_use = b_.file_uploader("usage.csv", type="csv", key="up_use")

if not (f_sub and f_use):
    st.info("Upload both files to continue. Nothing is loaded until you press the button below.")
else:
    sub_bytes, use_bytes = f_sub.getvalue(), f_use.getvalue()
    allow_older = st.session_state.get("allow_older", False)
    rep = _validate(sub_bytes, use_bytes, allow_older)
    with st.container(border=True):
        st.subheader("2 · Check")
        for e in rep.errors:
            st.error(e)
        for w in rep.warnings:
            st.warning(w)
        if rep.as_of is not None and rep.info:
            i = rep.info
            prev = i.get("previous_customers")
            C.cards([
                C.card("New data date", C.e(C.dfmt(rep.as_of)), f"Latest usage month {C.e(i['latest_usage_month'])}."),
                C.card("Customers", C.e(f"{i['customers']:,}"), (f"{i['customers'] - prev:+,} vs the current data. " if prev else "") + f"{i['still_subscribed']:,} still subscribed."),
                C.card("Usage rows", C.e(f"{i['usage_rows']:,}"), f"{i['duplicates_dropped']} exact duplicates will be dropped."),
                C.card("Silent subscribers", C.e(f"{i['silent_subscribers']:,}"), "Subscribed, but no usage after the signup month. Flagged for review, not scored."),
            ])
        if rep.ok:
            st.success("The files pass every check. Nothing has been loaded yet.")
        st.checkbox("Replace newer data with an older extract (rollback)", key="allow_older")

    if rep.ok:
        with st.container(border=True):
            st.subheader("3 · Run the update")
            up = _mlflow_up()
            C.sub("Loads the files, cleans them, rebuilds the monthly snapshots and scores every customer with the current champion model. "
                  "Retraining is optional: the model learns from history, so it needs refreshing now and then, not every month.")
            retrain = st.checkbox("Also retrain the model on the new data", value=False, disabled=not up,
                                  help="Needs the MLflow server (make mlflow)." if not up else "Takes about a minute; logs a new run and promotes the new version.")
            if not up:
                st.caption("MLflow is not running, so scoring will fail too. Start it with `make mlflow`, then reload this page.")
            if st.button("Run the monthly update", type="primary", disabled=not up):
                lines: list[str] = []
                with st.status("Running the monthly update", expanded=True) as status:
                    def progress(step: str, msg: str) -> None:
                        st.write(f"**{step}**: {msg}")
                        lines.append(step)
                    try:
                        res = refresh.run(sub_bytes, use_bytes, retrain=retrain, allow_older=allow_older, progress=progress)
                    except Exception as e:  # noqa: BLE001  (show the reason; nothing half-loaded is hidden)
                        status.update(label="The update stopped", state="error")
                        st.error(f"Stopped at **{lines[-1] if lines else 'checking'}**: {type(e).__name__}: {e}")
                        st.caption("Data from the earlier steps may already be loaded. Fix the cause and run again: every step can be repeated safely.")
                        st.stop()
                    status.update(label=f"Done. The dashboard now shows data to {C.dfmt(res['as_of'])}", state="complete")
                st.cache_data.clear()
                st.session_state["last_result"] = res
                st.rerun()

res = st.session_state.get("last_result")
if res:
    sc, pv = res["score"], res["previous"]
    with st.container(border=True):
        st.subheader("What changed")
        C.sub(f"Scores now run to {C.dfmt(res['as_of'])} and look 90 days ahead, to the end of {C.horizon_month(res['as_of'])}.")
        d_exp = f"{sc['expected_cancellations'] - pv['expected_cancellations']:+.0f} vs last run" if pv else ""
        d_top = f"{sc['bands']['35% and over'] - int(pv['highest_band']):+d} vs last run" if pv else ""
        C.cards([
            C.card("Customers scored", C.e(f"{sc['scored']:,}"), f"{sc['needs_review']} need review."),
            C.card("Expected cancellations", C.e(f"{sc['expected_cancellations']:.0f}"), d_exp),
            C.card("Highest-risk customers", C.e(f"{sc['bands']['35% and over']:,}"), d_top),
        ])
        if "train" in res:
            t = res["train"]
            st.info(f"Model retrained: version {t['model_version']} is now the champion. Cross-validated AUC {t['cv_auc']:.3f}, forward-in-time AUC {t['forward_auc']:.3f}.")
        mv = refresh.movers()
        if mv:
            st.markdown("**Newly in the highest-risk band since the previous month**")
            cfg = {"customer_id": st.column_config.LinkColumn("Customer", display_text=r"cust=(\d+)"), "risk_score_before": st.column_config.NumberColumn("Before", format="percent"),
                   "risk_score_now": st.column_config.NumberColumn("Now", format="percent"), "change": st.column_config.NumberColumn("Change", format="%+.0f%%"),
                   "situation_now": "Situation"}
            for k in ("newly_highest", "risers"):
                df = mv[k].assign(customer_id=lambda x: "/retention?cust=" + x.customer_id.astype(str), change=lambda x: x.change * 100)
                if k == "risers":
                    st.markdown("**Biggest increases in score**")
                st.dataframe(df, hide_index=True, width="stretch", column_config=cfg) if len(df) else st.caption("None.")
        st.page_link("views/retention.py", label="Open the Retention page", icon="➡️")

if len(hist):
    with st.container(border=True):
        st.subheader("Update history")
        st.dataframe(hist.assign(as_of=hist.as_of.dt.strftime("%Y-%m-%d"), ran_at=hist.ran_at.dt.strftime("%Y-%m-%d %H:%M")), hide_index=True, width="stretch",
                     column_config={"as_of": "Data to", "ran_at": "Ran at", "source": "Source", "model_version": "Model", "subscribed": "Subscribed", "scored": "Scored",
                                    "needs_review": "Needs review", "expected_cancellations": st.column_config.NumberColumn("Expected cancellations", format="%.0f"),
                                    "highest_band": "Highest band"})
