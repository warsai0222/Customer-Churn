"""Overview: who cancels, when, and why. Follows the filters; the deep dive and the findings list do not (as in the original)."""
import pandas as pd
import streamlit as st

import charts
import common as C
from churn import dashboard as D
from churn.thresholds import T

AS_OF = C.as_of()
d_all = C.customers()
H = D.headline(d_all, AS_OF)

OPTIONS = {
    "plan_type": ("Plan type", ["monthly", "annual"]),
    "plan_tier": ("Plan tier", ["basic", "plus", "premium"]),
    "acquisition_channel": ("Acquisition channel", ["organic", "paid_social", "partner", "promo_offer", "referral"]),
    "primary_device": ("Device", ["android", "ios", "web"]),
    "age_group": ("Age group", ["18-24", "25-34", "35-44", "45-54", "55+"]),
}


def _reset():
    for k in OPTIONS:
        st.session_state[f"f_{k}"] = ""


# ---- filters
with st.container(border=True):
    cols = st.columns([1, 1, 1.2, 1, 1, 0.9])
    for col, (key, (title, opts)) in zip(cols, OPTIONS.items()):
        col.selectbox(title, [""] + opts, key=f"f_{key}", format_func=lambda v: "All" if v == "" else D.label(v) if v[:1].isalpha() else v)
    cols[5].button("Reset filters", on_click=_reset, width="stretch")
    F = D.Filters(**{k: st.session_state.get(f"f_{k}", "") for k in OPTIONS})
    d = D.apply_filters(d_all, F)
    st.markdown(f"<p class='sub' style='margin:0'>Showing {C.b(len(d), 'int')} of {C.b(len(d_all), 'int')} customers</p>", unsafe_allow_html=True)

if d.empty:
    st.info("No customers match these filters.")
    st.stop()

K = D.kpi_row(d, len(d_all), AS_OF)

# ---- findings at a glance
C.section("Findings at a glance · for the current filters")
C.cards([
    C.card("Customers who canceled", C.e(D.fmt(K["churnRate"], "pct1")),
           f"{C.b(K['churned'], 'int')} of {C.b(K['customers'], 'int')} customers. Those still subscribed at {C.dfmt(AS_OF)} may yet cancel."),
    C.card("Canceled within 90 days", C.e(D.fmt(K["churn90"], "pct1")),
           f"Among {C.b(K['n90'], 'int')} customers with at least 90 days of history, so groups compare fairly."),
    C.card("Churn by plan type", f"{C.e(D.fmt(K['monthlyRate'], 'pct1'))} <small>monthly</small><br>{C.e(D.fmt(K['annualRate'], 'pct1'))} <small>annual</small>"),
    C.card("Annual customers who did not renew", C.e(D.fmt(K["nonRenewRate"], "pct1")),
           f"Of {C.b(K['renewN'], 'int')} annual customers who have reached the 12-month mark."),
    C.card("Median days to cancel", f"{C.e(D.fmt(K['medianTenure'], 'd0'))} <small>days</small>", "Among customers who canceled, counted from signup."),
])

st.write("")
C.cards([
    C.card("The question", text="Who cancels, when do they cancel, and why? The aim is to point retention effort at the customers and moments that matter most."),
    C.card("What was analysed", text=f"Subscription records for {C.b(H['customers'], 'int')} customers, looking at who cancels, when in their lifetime, and the reasons they give."),
    C.card("On the Retention tab", text="A churn-risk score for every customer who is subscribed today, the situations that carry the most risk, and a suggested first action "
                                         "for each customer. Look up any customer there to see their own page."),
])

C.section("Where to focus first · starting points to test (from the subscription records; the Retention tab adds usage)")
C.cards([
    C.card("1 · Annual renewals", text=f"About {C.b(H['nonRenewRate'], 'pct0')} of annual customers do not make it to renewal, and {C.b(H['annualPreShare'], 'pct0')} of annual "
                                       "cancellations happen between day 300 and 365. Reach out before day 300 with a renewal offer or a reminder of the value they get."),
    C.card("2 · First 3 months on monthly plans", text=f"Roughly {C.b(H['monthlyEarly'], 'pct0')} of monthly customers still subscribed cancel in each of their first three months. "
                                                       "A strong onboarding and early check-in would target that window."),
    C.card("3 · Promo-offer sign-ups", text=f"{C.b(H['promo90'], 'pct0')} of promo-offer customers cancel within 90 days, and {C.b(H['promoTooExpensive'], 'pct0')} of those who gave a "
                                             "reason said it was too expensive. Consider step-down pricing or a plan switch when the offer ends."),
])

# ---- segments and reasons, side by side
st.write("")
seg_col, rea_col = st.columns([1.15, 1])
with seg_col.container(border=True):
    h1, h2 = st.columns([3, 1])
    h1.subheader("Churn rate by segment")
    seg_by = h2.selectbox("Group by", list(D.DIMLABEL), format_func=D.DIMLABEL.get, key="seg_by")
    C.sub("Share of customers who have canceled, sorted high to low. Hover a bar for the 90-day churn of that group.")
    rows = D.seg_rows(d, seg_by, AS_OF)
    st.plotly_chart(charts.seg_chart(rows, K["churnRate"], D.DIMLABEL[seg_by]), width="stretch", key="seg")
    if len(rows) >= 2:
        top, low = rows.iloc[0], rows.iloc[-1]
        C.insight(f"<b>{C.e(D.label(top.group))}</b> has the highest churn ({C.b(top.rate, 'pct1')}) and <b>{C.e(D.label(low.group))}</b> the lowest "
                  f"({C.b(low.rate, 'pct1')}), a gap of {C.b((top.rate - low.rate) * 100, 'd1')} percentage points.")

with rea_col.container(border=True):
    st.subheader("Why customers cancel")
    C.sub("Stated reasons, as a share of customers who canceled and gave one.")
    rs = D.reasons(d_all, d)
    if len(rs):
        st.plotly_chart(charts.reasons_chart(rs), width="stretch", key="reasons")
    else:
        st.info("No customers match these filters.")
    rm = D.reason_meta(d)
    if rm["topReason"]:
        C.insight(f"<b>{C.e(rm['topReason'])}</b> is the most common stated reason ({C.b(rm['topShare'], 'pct0')} of the {C.b(rm['stated'], 'int')} customers who gave one). "
                  f"{C.b(rm['unknown'], 'int')} customers who canceled gave no reason and are left out of the chart.")


# ---- flow
C.section("Customers over time")
flow = D.flow_rows(d, d_all.signup_date.min(), AS_OF)
fs = D.flow_summary(flow)
with st.container(border=True):
    st.subheader("Joining, leaving and staying")
    C.sub("New and canceled customers in each calendar month, how many are still subscribed at the end of each month, and the monthly churn rate: customers who "
          "canceled as a share of everyone subscribed at any point in the month, which puts months of different size on a fair footing (dashed line is the average). "
          f"The data has no signups after {d_all.signup_date.max():%B %Y}.")
    a, b_, c_ = st.columns([1.35, 1, 1])
    a.markdown("**New and canceled customers**")
    a.plotly_chart(charts.flow_bars(flow), width="stretch", key="flow_bars")
    b_.markdown("**Customers still subscribed**")
    b_.plotly_chart(charts.flow_active(flow), width="stretch", key="flow_active")
    c_.markdown("**Monthly churn rate**")
    if fs and flow.rate.notna().any():
        c_.plotly_chart(charts.flow_rate(flow, fs["rateAvg"]), width="stretch", key="flow_rate")
    else:
        c_.info("Too few customers in this filter to show a monthly rate.")
    if fs:
        C.insight(f"The customer base peaked at {C.b(fs['peakActive'], 'int')} in {C.b(C.mon(fs['peakMonth']))}. With no new signups after that in this data, cancellations "
                  f"({C.b(fs['lastLeft'], 'int')} in {C.b(C.mon(fs['lastMonth']))}) shrink the base to {C.b(fs['lastActive'], 'int')}.")
        if flow.rate.notna().any():
            C.insight(f"On average {C.b(fs['rateAvg'], 'pct1')} of customers cancel in a given month, ranging from {C.b(fs['rateMin'], 'pct1')} to {C.b(fs['rateMax'], 'pct1')}. "
                      f"The latest month was {C.b(fs['rateLast'], 'pct1')}. Months with fewer than {T.display.min_month_customers} customers are left out.", tag="Churn rate")

# ---- lifecycle
C.section("Customer lifecycle")
left, right = st.columns(2)
with left.container(border=True):
    st.subheader("Risk of canceling, by month of life")
    C.sub("Of customers still subscribed at the start of each 30-day month of life, the share who cancel during it. Months with very few customers are left out.")
    haz = pd.concat([D.hazard(d[d.plan_type == "monthly"], "monthly"), D.hazard(d[d.plan_type == "annual"], "annual")])
    if haz.hazard.notna().any():
        st.plotly_chart(charts.hazard_chart(haz), width="stretch", key="haz")
        pk = lambda t: haz[(haz.type == t) & haz.hazard.notna()].sort_values("hazard", ascending=False).head(1)  # noqa: E731
        pa, pm = pk("annual"), pk("monthly")
        C.insight(f"Annual plans peak at {C.b(pa.hazard.iloc[0] if len(pa) else None, 'pct1')} in month {C.b(pa.month.iloc[0] if len(pa) else None, 'd0')}; "
                  f"monthly plans peak at {C.b(pm.hazard.iloc[0] if len(pm) else None, 'pct1')} in month {C.b(pm.month.iloc[0] if len(pm) else None, 'd0')}.")
    else:
        st.info("Too few customers in this filter to estimate risk by month.")
with right.container(border=True):
    h1, h2 = st.columns([2, 1])
    h1.subheader("Share still subscribed")
    km_by = h2.selectbox("Compare by", list(D.DIMLABEL), format_func=D.DIMLABEL.get, key="km_by")
    C.sub("How many customers are still subscribed after a given number of days. Customers who have not canceled yet are not counted as permanent subscribers. "
          "Very small groups are left out.")
    groups = D.km_groups(d, km_by)
    if groups:
        st.plotly_chart(charts.km_chart(groups), width="stretch", key="km")
    else:
        st.info("No group in this filter has enough customers.")
    ks = D.km_summary(d)
    C.insight(f"{C.b(ks['s30'], 'pct1')} of customers are still subscribed after 30 days, {C.b(ks['s90'], 'pct1')} after 90 days and {C.b(ks['s365'], 'pct1')} after 12 months.")

# ---- cohorts
with st.container(border=True):
    st.subheader("Do newer customers churn more?")
    C.sub("New customers by signup month, and the share of each month's signups who canceled within 60 days. Every signup has at least 60 days of history, so months compare fairly.")
    co, cs = D.cohorts(d, AS_OF), D.cohort_summary(d, AS_OF)
    a, b_ = st.columns(2)
    a.markdown("**New customers by signup month**")
    a.plotly_chart(charts.cohort_n(co), width="stretch", key="cohort_n")
    b_.markdown("**Canceled within 60 days, by signup month**")
    b_.plotly_chart(charts.cohort_rate(co, cs["overall60"] if cs else None), width="stretch", key="cohort_rate")
    if cs:
        C.insight(f"60-day churn ranges from {C.b(cs['lowRate'], 'pct1')} ({C.e(cs['lowMonth'])} signups) to {C.b(cs['highRate'], 'pct1')} ({C.e(cs['highMonth'])}), "
                  f"across months with at least {T.display.min_cohort_signups} signups. Across all signups in the filter it is {C.b(cs['overall60'], 'pct1')} (dashed line).")

# ---- annual deep dive (ignores the plan type filter)
C.section("Deep dive · annual plans (ignores the plan type filter)")
d_any = D.apply_filters(d_all, F, ignore_type=True)
with st.container(border=True):
    st.subheader("Annual customers cancel just before renewal")
    C.sub("An annual plan implies a 12-month term, yet almost every annual customer who cancels does so before day 365. When exactly?")
    hist, phase, asum = D.annual_hist(d_any), D.annual_phase(d_any, AS_OF), D.annual_summary(d_any, AS_OF)
    a, b_ = st.columns(2)
    if hist["count"].sum():
        a.plotly_chart(charts.ann_hist(hist), width="stretch", key="ann_hist")
    else:
        a.info("No annual-plan cancellations match these filters.")
    if phase.customers.sum():
        b_.plotly_chart(charts.ann_phase(phase), width="stretch", key="ann_phase")
    else:
        b_.info("No annual customers in this filter have reached the 12-month mark.")
    C.insight(f"{C.b(asum['preShare'], 'pct1')} of annual cancellations fall between day 300 and day 365, and only {C.b(asum['early300'], 'pct1')} of annual customers cancel before day 300. "
              f"Of the {C.b(asum['eligible'], 'int')} annual customers who reached month 12, {C.b(asum['nonRenew'], 'pct1')} canceled before it and "
              f"{C.b(asum['renewed'], 'pct1')} were still subscribed at day 365.")
    st.caption("The data has cancellation dates but no contract end dates, so this cluster could be customers switching off auto-renew shortly before the term ends. "
               "Either way, the weeks before renewal are the window to act in.")

# ---- findings (all customers, no filters)
C.section("What the analysis surfaced · all customers, no filters")
findings = [
    f"Plan type, not price tier, separates churners. Monthly plans lose {C.b(H['monthlyRate'], 'pct1')} of customers and annual plans {C.b(H['annualRate'], 'pct1')}, "
    f"while the three plan tiers sit close together ({C.b(H['tierMin'], 'pct1')} to {C.b(H['tierMax'], 'pct1')}).",
    f"Annual plans delay churn rather than prevent it. {C.b(H['nonRenewRate'], 'pct1')} of annual customers who reached month 12 did not renew, close to the "
    f"{C.b(H['monthlyChurn365'], 'pct1')} of monthly customers who have canceled by day 365.",
    f"Monthly customers are most at risk early: about {C.b(H['monthlyEarly'], 'pct1')} of those still subscribed cancel in each of their first three months.",
    f"Acquisition channel matters. {C.b(H['topChannel'])} customers cancel within 90 days {C.b(H['topChannel90'], 'pct1')} of the time, against {C.b(H['lowChannel90'], 'pct1')} "
    f"for {C.b(H['lowChannel'])} customers.",
    f"{C.b(H['topReason'])} is the leading stated reason, at {C.b(H['topReasonShare'], 'pct0')} of cancellations that gave one.",
    f"Age groups are similar too ({C.b(H['ageMin'], 'pct1')} to {C.b(H['ageMax'], 'pct1')}). Who a customer is says little here, so what they do with the product, "
    "which means usage data, is the next thing to examine.",
]
with st.container(border=True):
    st.markdown("<div class='findings'>" + "".join(f"<div class='finding'><span class='n'>{i}</span><span>{f}</span></div>"
                                                   for i, f in enumerate(findings, 1)) + "</div>", unsafe_allow_html=True)

with st.expander("Definitions"):
    st.markdown(
        f"- **Churn rate:** share of customers who have canceled by {C.dfmt(AS_OF)}.\n"
        "- **90-day churn:** share who canceled within 90 days of signup, among customers who had a full 90 days to do so.\n"
        "- **Risk by month of life:** of customers still subscribed at the start of a 30-day window of their life, the share who cancel during it.\n"
        "- **Still subscribed:** share of customers who have not canceled after a number of days, allowing for customers who may yet cancel.\n"
        "- **Non-renewal:** an annual customer who canceled before day 365.")
