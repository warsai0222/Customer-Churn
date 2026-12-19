"""Retention: who is at risk, why, and what to try first. Select a customer (or open ?cust=<id>) and the page becomes theirs."""
import streamlit as st

import charts
import common as C
from churn import dashboard as D
from churn.thresholds import T

AS_OF = C.as_of()
A = C.actions()
PB = C.playbook()

C.section("Retention · who is at risk, why, and what to try first")

# ---- picker (the customer lives in the URL, so a customer page can be linked to)
cust = str(st.query_params.get("cust", "")).strip()
ids = sorted(A.customer_id, key=int)
by_id = A.set_index("customer_id")


def _opt_label(i: str) -> str:
    if i == "":
        return "Choose or type a customer ID"
    r = by_id.loc[i]
    return f"{i} · {D.label(r.plan_type)}, day {int(r.tenure_days)}, " + ("needs review" if r.risk_band == "not scored" else r.risk_band)


with st.container(border=True):
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    pick = c1.selectbox("Look up a customer", [""] + ids, index=([""] + ids).index(cust) if cust in ids else 0, format_func=_opt_label, key="cust_pick")
    if c2.button("Show all customers", width="stretch"):
        st.query_params.clear()
        st.session_state["cust_pick"] = ""
        st.rerun()
    C.sub("Type a customer ID, or click a customer in the list below. The whole page then switches to that one customer: their risk score, what they have been doing and a "
          f"suggested first action. Scores are as of {C.dfmt(AS_OF)} and look 90 days ahead.")
    if cust and cust not in ids:
        st.warning(f'No customer with the ID "{cust}". Pick one from the list, or clear the box to see everyone.')
if pick != cust and (pick or cust in ids):
    if pick:
        st.query_params["cust"] = pick
    else:
        st.query_params.clear()
    st.rerun()

view = D.customer_view(A, PB, cust) if cust else None


def steps(items: list[str]) -> None:
    st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(items, 1)))


# =========================================================================== customer page
if view:
    c = view
    with st.container(border=True):
        h1, h2 = st.columns([4, 1], vertical_alignment="center")
        h1.markdown(f"<p class='lab' style='font-size:12px;letter-spacing:.06em;text-transform:uppercase;opacity:.6;margin:0'>Customer</p>"
                    f"<p class='big' style='font-family:Georgia,serif;font-size:34px;margin:0'>{C.e(c['id'])}</p>", unsafe_allow_html=True)
        if h2.button("← All customers", width="stretch"):
            st.query_params.clear()
            st.session_state["cust_pick"] = ""
            st.rerun()
        st.markdown(f"<b>{C.e(c['plan'])}</b> plan (<b>{C.e(c['tier'])}</b> tier), joined through <b>{C.e(c['channel'])}</b>. Signed up in <b>{C.e(c['signup'])}</b>, "
                    f"now on day <b>{c['tenure']}</b> of their subscription.", unsafe_allow_html=True)

    if c["review"]:
        st.markdown(C.card("Not scored · needs review", text="This customer is still subscribed but has no usage recorded after their signup month, so the model cannot judge "
                                                              "their risk fairly. They may have stopped using the product and still be paying, or the usage data may be missing."),
                    unsafe_allow_html=True)
    else:
        C.cards([
            C.card("Risk score", C.e(D.fmt(c["score"], "pct0")),
                   f"Chance of cancelling in the next 90 days. Band: {C.b(c['band'])}. Higher than {C.b(c['riskerThan'], 'pct0')} of scored customers."),
            C.card("Suggested priority", text=f"<b>{C.e(c['priority'])}</b>", note="Based on the risk band."),
            C.card("Situation", text=f"<b>{C.e(c['sitTitle'])}</b>", note=C.e(c["rankText"])),
        ])
        with st.container(border=True):
            st.subheader("Where this customer sits")
            st.plotly_chart(charts.risk_meter(c["score"], c["band"]), width="stretch", key="meter")
            C.sub("The score comes from the model, and it uses more detail (plan, channel, exact usage) than the situation below, so the two can differ for one customer.")

    with st.container(border=True):
        st.markdown("<p class='sub' style='margin:0;text-transform:uppercase;letter-spacing:.06em'>Suggested first action</p>", unsafe_allow_html=True)
        st.subheader(c["sitTitle"])
        st.markdown(f"<p class='note'>How strong the evidence of risk is: <b>{C.e(c['sitConfidence'])}</b></p>", unsafe_allow_html=True)
        st.write(c["sitSummary"])
        if c["timing"]:
            st.markdown(f"**Timing:** {c['timing']}")
        steps(c["steps"])
        st.markdown(f"**Avoid:** {c['avoid']}")
        if c["sitRate"] is not None:
            C.insight(f"{C.b(c['sitRate'], 'pct0')} of past customers in this situation cancelled within 90 days, {C.b(c['rateMultiple'], 'd1')} times the overall rate of "
                      f"{C.b(c['baseRate'], 'pct1')}.", tag="Past data")
        for on, t, s_, st_, av in ((c["fTix"], c["tixTitle"], c["tixSummary"], c["tixSteps"], c["tixAvoid"]),
                                   (c["fPromo"], c["promoTitle"], c["promoSummary"], c["promoSteps"], c["promoAvoid"])):
            if on:
                st.markdown(f"<div class='flag'><p class='lab'>{C.e(t)}</p><p>{C.e(s_)}</p></div>", unsafe_allow_html=True)
                steps(st_)
                st.markdown(f"**Avoid:** {av}")
        st.caption("These are ideas to test, not proven fixes. The data shows what this customer has done, not why they might leave.")

    if not c["review"]:
        with st.container(border=True):
            st.subheader("Why the model scores them this way")
            C.sub("The factors that push this customer's score up the most, shown only when they are true for this customer.")
            if c["reasons"]:
                st.markdown("\n".join(f"- {r}" for r in c["reasons"]))
            else:
                st.markdown("- No single standout reason. The score is low or built from several small things.")

    with st.container(border=True):
        st.subheader("What they have been doing")
        C.sub("Workouts each month over the last 12 months since signup, against the median customer on the same plan at the same stage. A gap means no usage was recorded that month.")
        u = D.customer_usage(C.usage_for(cust), c["signup"], AS_OF)
        if u.empty or not u.present.any():
            st.info("No usage is recorded for this customer in the last 12 months.")
        else:
            st.plotly_chart(charts.usage_chart(u), width="stretch", key="usage")
            a, b_ = st.columns(2)
            a.markdown("**Classes booked**")
            a.plotly_chart(charts.month_bars(u, "classes", "Classes booked", C.C0), width="stretch", key="classes")
            b_.markdown("**Support tickets**")
            b_.plotly_chart(charts.month_bars(u, "tickets", "Support tickets", C.C1), width="stretch", key="tickets")

    C.cards([
        C.card("Workouts a month, recently", C.e(D.fmt(c["w3"], "d1")), f"Average of the last 3 months. The median for this plan is {C.b(c['typicalW3'], 'd1')}."),
        C.card("Workouts a month since signup", C.e(D.fmt(c["wAll"], "d1"))),
        C.card("Usage trend", text=f"<b>{C.e(c['trendText'])}</b>"),
        C.card("Classes booked a month, recently", C.e(D.fmt(c["cls"], "d1"))),
        C.card("Support tickets, last 3 months", C.e(D.fmt(c["tix"], "d0"))),
    ])
    st.stop()

# =========================================================================== portfolio page
S_ = D.r_summary(A)
C.cards([
    C.card("Customers scored", C.e(D.fmt(S_["scored"], "int")),
           f"Subscribed at {C.dfmt(AS_OF)}. A further {C.b(S_['review'], 'int')} need review (no usage recorded since the signup month) and have no score."),
    C.card(f"Expected cancellations by end of {C.horizon_month(AS_OF)}", C.e(D.fmt(S_["expected"], "d0")),
           "Every customer's score added up. A rough guide: on the latest test the scores ran a little high, so the real number may be lower."),
    C.card("Highest-risk customers", C.e(D.fmt(S_["topN"], "int")),
           f"A score of {T.bands.edges[-1]:.0%} or more. They are {C.b(S_['topShare'], 'pct0')} of those scored but about {C.b(S_['topExpShare'], 'pct0')} of the expected cancellations."),
])
st.write("")
a, b_ = st.columns(2)
with a.container(border=True):
    st.subheader("Customers by risk band")
    C.sub("The model's estimate of the chance each customer cancels in the next 90 days. Most customers are low risk, and a small group holds much of the risk.")
    st.plotly_chart(charts.band_chart(D.r_bands(A)), width="stretch", key="bands")
SIT = D.r_sit(A, PB)
with b_.container(border=True):
    st.subheader("Where the cancellations are expected")
    C.sub('Customers grouped by their situation. "Cancelled in the past" is what happened to customers in the same situation in the data.')
    st.plotly_chart(charts.sit_chart(SIT), width="stretch", key="sits")

with st.container(border=True):
    st.subheader("What to try first, by situation")
    C.sub("Starting points, not proven fixes. The data shows who is at risk and what they did, but not what makes them stay, so test each idea on a small group first. "
          "Click a row to list its customers.")
    tbl = SIT.assign(past=SIT.pastRate.map(lambda v: "not scored" if v is None or v != v else f"{v:.0%}"))[["title", "confidence", "customers", "top", "past", "firstStep"]]
    ev = st.dataframe(tbl, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="sit_table",
                      column_config={"title": "Situation", "confidence": "Evidence", "customers": st.column_config.NumberColumn("Customers"),
                                     "top": st.column_config.NumberColumn("In highest band"), "past": "Cancelled in the past (90 days)", "firstStep": "First thing to try"})
    sel = ev.selection.rows
    if sel and st.session_state.get("_sit_applied") != sel[0]:
        st.session_state["qsit"] = SIT.key.iloc[sel[0]]
        st.session_state["_sit_applied"] = sel[0]

with st.container(border=True):
    h1, h2 = st.columns([3, 1], vertical_alignment="bottom")
    h1.subheader("Customers to contact first")
    keys = [""] + list(SIT.key)
    titles = {"": "All customers", **dict(zip(SIT.key, SIT.title))}
    qsit = h2.selectbox("Situation", keys, format_func=titles.get, key="qsit")
    queue, matching = D.r_queue(A, PB, qsit)
    C.sub(f"Showing {C.b(len(queue), 'int')} of {C.b(matching, 'int')} customers, highest score first. Click a customer to open their page.")
    qt = queue.assign(score=queue.score * 100)
    qe = st.dataframe(qt, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="queue_table",
                      column_config={"customer_id": "Customer", "plan": "Plan", "day": st.column_config.NumberColumn("Day"),
                                     "score": st.column_config.NumberColumn("Score", format="%.0f%%"), "band": "Band", "situation": "Situation", "reason": "Main reason"})
    if qe.selection.rows:
        st.query_params["cust"] = str(queue.customer_id.iloc[qe.selection.rows[0]])
        st.rerun()

with st.expander("How to read this page"):
    st.markdown(
        "- **Risk score:** the model's estimate of the chance a customer cancels in the next 90 days, from their plan, how they joined, how long they have been subscribed and their recent usage.\n"
        "- **Expected cancellations:** the scores added up. It says roughly how many customers will cancel, not which ones.\n"
        '- **Situation:** a simple label from the data, such as the weeks before an annual renewal, or usage that has dropped off. "Cancelled in the past" is the share of '
        "customers in that situation who cancelled within 90 days in the earlier data.\n"
        "- **Suggested actions** are ideas to test. We can see what customers did, not why they would leave, so no action here is proven to keep anyone.")
