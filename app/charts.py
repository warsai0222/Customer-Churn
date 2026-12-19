"""Plotly versions of the dashboard charts. Each function takes the frames from churn.dashboard and returns a figure."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from churn import dashboard as D
from common import BAND_OPACITY, C0, C1, REF

FONT = dict(size=12)
GRID = "rgba(128,128,128,.22)"
PLAN_COLOR = {"monthly": C0, "annual": C1}     # a plan type keeps its color on every chart
pct0 = lambda v: f"{v:.0%}"  # noqa: E731
pct1 = lambda v: f"{v:.1%}"  # noqa: E731
n0 = lambda v: f"{v:,.0f}"  # noqa: E731


def _base(fig: go.Figure, height: int, legend: bool = True, ml: int = 50, mr: int = 16, mt: int = 8, mb: int = 40) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=ml, r=mr, t=mt, b=mb), font=FONT, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=legend, legend=dict(orientation="h", y=1.12, x=0, font=dict(size=12)),
                      hoverlabel=dict(font_size=12))
    fig.update_xaxes(showline=False, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showline=False, gridcolor=GRID, zeroline=False)
    return fig


def _month_axis(fig: go.Figure, max_labels: int = 5) -> go.Figure:
    """Category month axis ("2025-07"): label every nth month horizontally as "Jul 2025" instead of tilting all of them."""
    cats = list(dict.fromkeys(str(x) for t in fig.data for x in (t.x if t.x is not None else [])))
    step = max(1, -(-len(cats) // max_labels))
    shown = cats[::step]
    fig.update_xaxes(type="category", tickmode="array", tickvals=shown, tickangle=0, showgrid=False,
                     ticktext=[pd.Timestamp(c + "-01").strftime("%b %Y") if len(c) == 7 else c for c in shown])
    return fig


def seg_chart(rows, overall, dim_label: str) -> go.Figure:
    names = [D.label(g) for g in rows.group][::-1]
    r = rows.iloc[::-1]
    hover = [f"<b>{n}</b><br>Churn rate {pct1(x.rate)} (95% range {pct1(x.lo)} to {pct1(x.hi)})<br>{n0(x.churned)} of {n0(x.customers)} canceled"
             + (f"<br>90-day churn {pct1(x.churn90)} (n={n0(x.n90)})" if x.churn90 is not None else "") for n, x in zip(names, r.itertuples())]
    fig = go.Figure(go.Bar(y=names, x=r.rate, orientation="h", marker_color=C0, hovertext=hover, hoverinfo="text",
                           error_x=dict(type="data", symmetric=False, array=r.hi - r.rate, arrayminus=r.rate - r.lo, color="rgba(128,128,128,.8)", thickness=1.5),
                           name="Churn rate"))
    for n, x in zip(names, r.itertuples()):      # labels sit past the end of the whisker
        fig.add_annotation(x=x.hi, y=n, text=f"{pct0(x.rate)} · n={n0(x.customers)}", showarrow=False, xanchor="left", xshift=8, font=dict(size=12))
    if overall is not None:
        fig.add_vline(x=overall, line_dash="dash", line_color=REF, line_width=1.5)
        fig.add_annotation(x=overall, y=1.0, yref="paper", text=f"All customers in the filter ({pct1(overall)})", showarrow=False,
                           yshift=12, font=dict(size=11, color=REF))
    _base(fig, max(250, 60 + 56 * len(names)), legend=False, ml=10, mr=120)
    fig.update_xaxes(tickformat=".0%", range=[0, max(0.5, float(r.hi.max()) * 1.1)])
    fig.update_yaxes(automargin=True, showgrid=False)
    return fig


def flow_bars(f) -> go.Figure:
    hover = [f"<b>{x.month}</b><br>{n0(x.joined)} new customers<br>{n0(x.left)} canceled<br>Net change: {x.joined - x.left:+,}" for x in f.itertuples()]
    fig = go.Figure([go.Bar(x=f.month, y=f.joined, name="New customers", marker_color=C0, hovertext=hover, hoverinfo="text"),
                     go.Bar(x=f.month, y=f.left, name="Canceled", marker_color=C1, hovertext=hover, hoverinfo="text")])
    fig.update_layout(barmode="group", bargap=0.2)
    return _month_axis(_base(fig, 320, mb=44, mt=40))


def flow_active(f) -> go.Figure:
    hover = [f"<b>{x.month}</b><br>{n0(x.active)} customers still subscribed at month end<br>+{n0(x.joined)} joined, −{n0(x.left)} canceled" for x in f.itertuples()]
    fig = go.Figure(go.Scatter(x=f.month, y=f.active, mode="lines+markers", line=dict(color=C0, width=2), marker=dict(size=8, color=C0, line=dict(width=2, color="white")),
                               hovertext=hover, hoverinfo="text", name="Active customers"))
    _month_axis(_base(fig, 320, legend=False, mb=44, ml=60, mt=40))
    return fig.update_yaxes(rangemode="tozero", tickformat=",")


def flow_rate(f, avg) -> go.Figure:
    r = f[f.rate.notna()]
    hover = [f"<b>{x.month}</b><br>{pct1(x.rate)} of customers canceled this month<br>{n0(x.left)} of {n0(x.exposed)} who were subscribed at some point in it" for x in r.itertuples()]
    fig = go.Figure(go.Scatter(x=r.month, y=r.rate, mode="lines+markers", line=dict(color=C1, width=2), marker=dict(size=8, color=C1, line=dict(width=2, color="white")),
                               hovertext=hover, hoverinfo="text", name="Monthly churn rate"))
    if avg is not None:
        fig.add_hline(y=avg, line_dash="dash", line_color=REF, annotation_text=f"Average {pct1(avg)}", annotation_position="bottom right")
    _month_axis(_base(fig, 320, legend=False, mb=44, mt=40))
    return fig.update_yaxes(tickformat=".0%", rangemode="tozero")


def hazard_chart(h) -> go.Figure:
    fig = go.Figure()
    for plan, color in (("monthly", C0), ("annual", C1)):
        v = h[(h.type == plan) & h.hazard.notna()]
        if v.empty:
            continue
        hover = [f"<b>{D.label(plan)} plans, month {x.month}</b><br>{pct1(x.hazard)} of active customers canceled<br>{n0(x.events)} cancellations, {n0(x.atRisk)} customers at risk" for x in v.itertuples()]
        fig.add_trace(go.Scatter(x=v.month, y=v.hazard, mode="lines+markers", name=f"{D.label(plan)} plans", line=dict(color=color, width=2),
                                 marker=dict(size=8, color=color, line=dict(width=2, color="white")), hovertext=hover, hoverinfo="text"))
    _base(fig, 320, mb=50).update_xaxes(title="Month of life (30-day windows since signup)", dtick=2, range=[0.5, 18.5], showgrid=False)
    return fig.update_yaxes(tickformat=".0%", rangemode="tozero")


def km_chart(groups: dict) -> go.Figure:
    palette = [C0, C1, "#2a9d6f", "#8e5bd0", "#c4a000", "#d6336c"]
    fig = go.Figure()
    for i, (g, (n, pts)) in enumerate(groups.items()):
        fig.add_trace(go.Scatter(x=pts.t, y=pts.s, mode="lines", line=dict(color=PLAN_COLOR.get(str(g), palette[i % len(palette)]), width=2, shape="hv"),
                                 name=f"{D.label(g)} (n={n0(n)})", hovertemplate=f"{D.label(g)}: %{{y:.1%}} still subscribed<extra></extra>"))
    max_t = max((p.t.max() for _, p in groups.values()), default=400)
    if max(400, max_t) >= 365:
        fig.add_vline(x=365, line_dash="dash", line_color=REF, annotation_text="12 months", annotation_position="top right")
    _base(fig, 320, mb=50).update_xaxes(title="Days since signup", range=[0, max(400, max_t)], showgrid=False)
    fig.update_layout(hovermode="x unified")
    return fig.update_yaxes(tickformat=".0%", range=[0, 1.02])


def reasons_chart(r) -> go.Figure:
    v = r.iloc[::-1]
    hover = [f"<b>{r}</b><br>{pct1(sh)} of stated reasons in this filter ({n0(c)} customers)<br>{pct1(bs)} across all customers"
             for r, sh, bs, c in zip(v.reason, v.share, v.baseShare, v["count"])]
    fig = go.Figure([
        go.Bar(y=v.reason, x=v.share, orientation="h", marker_color=C0, name="Bar: share in the current filter", hovertext=hover, hoverinfo="text",
               text=[pct0(s) for s in v.share], textposition="outside", cliponaxis=False),
        go.Scatter(y=v.reason, x=v.baseShare, mode="markers", name="Tick: share across all customers", hovertext=hover, hoverinfo="text",
                   marker=dict(symbol="line-ns", size=22, color="#222", line=dict(width=2.5, color="#222")))])
    _base(fig, 70 + 44 * len(v), ml=10, mr=50).update_xaxes(tickformat=".0%", range=[0, max(0.5, float(max(v.share.max(), v.baseShare.max())) * 1.15)])
    return fig.update_yaxes(automargin=True, showgrid=False)


def cohort_n(c) -> go.Figure:
    fig = go.Figure(go.Bar(x=c.month, y=c.customers, marker_color=C0, hovertext=[f"<b>{x.month}</b><br>{n0(x.customers)} new customers" for x in c.itertuples()],
                           hoverinfo="text", name="New customers"))
    _month_axis(_base(fig, 280, legend=False, mb=44))
    return fig


def cohort_rate(c, overall) -> go.Figure:
    hover = [f"<b>{x.month}</b><br>{pct1(x.churn60)} canceled within 60 days<br>out of {n0(x.customers)} signups" for x in c.itertuples()]
    fig = go.Figure(go.Scatter(x=c.month, y=c.churn60, mode="lines+markers", line=dict(color=C1, width=2), marker=dict(size=8, color=C1, line=dict(width=2, color="white")),
                               hovertext=hover, hoverinfo="text", name="60-day churn"))
    if overall is not None:
        fig.add_hline(y=overall, line_dash="dash", line_color=REF)
    _month_axis(_base(fig, 280, legend=False, mb=44))
    return fig.update_yaxes(tickformat=".0%", rangemode="tozero")


def ann_hist(h) -> go.Figure:
    hover = [f"<b>Days {a} to {b - 1}</b><br>{n0(c)} annual customers canceled" for a, b, c in zip(h["from"], h["to"], h["count"])]
    fig = go.Figure(go.Bar(x=h["from"] + 7.5, y=h["count"], width=14, marker_color=C1, hovertext=hover, hoverinfo="text", name="Canceled"))
    for d, t, pos in ((300, "day 300", "top left"), (365, "12 months", "top right")):
        fig.add_vline(x=d, line_dash="dash", line_color=REF, annotation_text=t, annotation_position=pos)
    _base(fig, 290, legend=False, mt=24, mb=50).update_xaxes(title="Days since signup", range=[0, 540], showgrid=False)
    return fig


def ann_phase(p) -> go.Figure:
    v = p.iloc[::-1]
    colors = [C0, C1, C1]
    hover = [f"<b>{x.phase}</b><br>{pct1(x.share)} of annual customers who reached month 12<br>{n0(x.customers)} customers" for x in v.itertuples()]
    fig = go.Figure(go.Bar(y=v.phase, x=v.share, orientation="h", marker=dict(color=colors, opacity=1), hovertext=hover, hoverinfo="text",
                           text=[f"{pct0(x.share)} · {n0(x.customers)}" for x in v.itertuples()], textposition="outside", cliponaxis=False))
    fig.data[0].marker.opacity = [1, 1, 0.55]
    _base(fig, 230, legend=False, ml=10, mr=90)
    fig.update_xaxes(tickformat=".0%", range=[0, max(0.6, float(v.share.max()) * 1.25)])
    return fig.update_yaxes(automargin=True, showgrid=False)


# ----------------------------------------------------------------------------- retention

def band_chart(rows) -> go.Figure:
    v = rows.iloc[::-1]
    names = [f"Risk {b} in the next 90 days" for b in v.band]
    hover = [f"<b>Risk {x.band}</b><br>{n0(x.customers)} customers ({n0(x.annual)} annual, {n0(x.monthly)} monthly)<br>"
             f"Average score {pct0(x.avg) if x.avg is not None else '—'}<br>About {x.expected:.0f} expected cancellations" for x in v.itertuples()]
    fig = go.Figure(go.Bar(y=names, x=v.customers, orientation="h", marker=dict(color=C0, opacity=[BAND_OPACITY[3 - i] for i in range(4)]),
                           hovertext=hover, hoverinfo="text",
                           text=[f"{n0(x.customers)} · about {x.expected:.0f} expected to cancel" for x in v.itertuples()], textposition="outside", cliponaxis=False))
    _base(fig, 250, legend=False, ml=10, mr=190)
    fig.update_xaxes(range=[0, float(v.customers.max()) * 1.05], showgrid=False, showticklabels=False)
    return fig.update_yaxes(automargin=True, showgrid=False)


def sit_chart(rows) -> go.Figure:
    v = rows[rows.key != "review"].iloc[::-1]
    hover = [f"<b>{x.title}</b><br>{n0(x.customers)} customers, {n0(x.top)} in the highest band<br>About {x.expected:.0f} expected cancellations"
             + (f"<br>{pct1(x.pastRate)} of past customers in this situation cancelled within 90 days" if x.pastRate is not None else "") for x in v.itertuples()]
    fig = go.Figure(go.Bar(y=v.title, x=v.expected, orientation="h", marker_color=C0, hovertext=hover, hoverinfo="text",
                           text=[f"about {x.expected:.0f} · {n0(x.customers)} customers" + (f" · {pct0(x.pastRate)} cancelled in the past" if x.pastRate is not None else "")
                                 for x in v.itertuples()], textposition="outside", cliponaxis=False))
    _base(fig, 80 + 52 * len(v), legend=False, ml=10, mr=330)
    fig.update_xaxes(range=[0, float(v.expected.max()) * 1.05], showgrid=False, showticklabels=False)
    return fig.update_yaxes(automargin=True, showgrid=False)


def risk_meter(score: float, band: str) -> go.Figure:
    edges = [(0, .10), (.10, .20), (.20, .35), (.35, 1.0)]
    bi = max(0, D.BANDS.index(band)) if band in D.BANDS else 0
    fig = go.Figure()
    for i, name in enumerate(D.BANDS):
        fig.add_shape(type="rect", x0=i + 0.02, x1=i + 0.98, y0=0.45, y1=0.7, line_width=0, fillcolor=C0, opacity=BAND_OPACITY[i] * (1 if i == bi else 0.55))
        fig.add_annotation(x=i + 0.5, y=0.15, text=name, showarrow=False, font=dict(size=11))
    frac = min(1, max(0, (score - edges[bi][0]) / (edges[bi][1] - edges[bi][0])))
    px = bi + 0.02 + frac * 0.96
    fig.add_trace(go.Scatter(x=[px], y=[0.78], mode="markers+text", marker=dict(symbol="triangle-down", size=14, color="#222"),
                             text=[f"<b>{pct0(score)}</b>"], textposition="top center", hovertext=[f"Score {pct1(score)}<br>Band: {band}<br>Chance of cancelling in the next 90 days, as estimated by the model"],
                             hoverinfo="text"))
    _base(fig, 130, legend=False, ml=4, mr=4, mt=4, mb=4)
    fig.update_xaxes(range=[0, 4], visible=False, showgrid=False)
    return fig.update_yaxes(range=[0, 1.2], visible=False, showgrid=False)


MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _mlabel(m: str) -> str:
    return MON[int(m[5:]) - 1]


def usage_chart(u) -> go.Figure:
    pts = u[u.present]
    hover = [f"<b>{x.month}</b><br>{x.workouts:.0f} workouts" + (f"<br>Typical customer: {x.peer:.0f}" if x.peer is not None and x.peer == x.peer else "")
             + f"<br>{x.classes:.0f} classes booked, {x.tickets:.0f} support tickets" for x in pts.itertuples()]
    fig = go.Figure([
        go.Scatter(x=u.month, y=u.peer, mode="lines", name="Typical customer on the same plan at the same stage", line=dict(color=REF, width=2, dash="dash"),
                   hoverinfo="skip", connectgaps=False),
        go.Scatter(x=pts.month, y=pts.workouts, mode="lines+markers", name="This customer", line=dict(color=C0, width=2.5),
                   marker=dict(size=8, color=C0, line=dict(width=2, color="white")), hovertext=hover, hoverinfo="text")])
    _base(fig, 300, mb=40, ml=40)
    fig.update_xaxes(tickvals=list(u.month), ticktext=[_mlabel(m) for m in u.month], showgrid=False)
    return fig.update_yaxes(rangemode="tozero")


def month_bars(u, field: str, name: str, color: str) -> go.Figure:
    pts = u[u.present]
    hover = [f"<b>{x.month}</b><br>{getattr(x, field):.0f} {name.lower()}" for x in pts.itertuples()]
    fig = go.Figure(go.Bar(x=pts.month, y=pts[field], marker_color=color, hovertext=hover, hoverinfo="text"))
    _base(fig, 220, legend=False, ml=36, mb=36)
    fig.update_xaxes(tickvals=list(u.month), ticktext=[_mlabel(m) for m in u.month], showgrid=False, range=[-0.6, len(u) - 0.4])
    return fig.update_yaxes(rangemode="tozero", dtick=1 if pts[field].max() <= 6 else None)
