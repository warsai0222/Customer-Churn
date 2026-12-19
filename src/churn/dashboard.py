"""Calculations behind the dashboard pages (a port of the original dashboard's JavaScript, number for number).

Everything here takes plain DataFrames read from the gold layer, so it can be tested without Streamlit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from .thresholds import BAND_LABELS, T

BANDS = list(BAND_LABELS)
DIMLABEL = {"plan_type": "Plan type", "plan_tier": "Plan tier", "acquisition_channel": "Acquisition channel",
            "primary_device": "Primary device", "age_group": "Age group"}


def label(s) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    t = str(s).replace("_", " ")
    return t[:1].upper() + t[1:]


def rate(a, b):
    return a / b if b else None


def wilson(x: float, n: float) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    z = 1.96
    p = x / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - a) / d, (c + a) / d


@dataclass(frozen=True)
class Filters:
    plan_type: str = ""
    plan_tier: str = ""
    acquisition_channel: str = ""
    primary_device: str = ""
    age_group: str = ""


def prepare(customers: pd.DataFrame) -> pd.DataFrame:
    d = customers.copy()
    d["signup_date"] = pd.to_datetime(d.signup_date)
    d["churn"] = d.churn.astype(int)
    d["reason"] = d.cancel_reason.where(d.cancel_reason.notna(), None)
    return d


def apply_filters(d: pd.DataFrame, f: Filters, ignore_type: bool = False) -> pd.DataFrame:
    m = pd.Series(True, index=d.index)
    for col, val in f.__dict__.items():
        if val and not (ignore_type and col == "plan_type"):
            m &= d[col] == val
    return d[m]


def _signed_up_by(d: pd.DataFrame, as_of: pd.Timestamp, days: int) -> pd.DataFrame:
    return d[d.signup_date <= as_of - pd.Timedelta(days=days)]


def _stated(d: pd.DataFrame) -> pd.DataFrame:
    return d[(d.churn == 1) & d.reason.notna() & (d.reason != "unknown")]


def kpi_row(d: pd.DataFrame, total: int, as_of: pd.Timestamp) -> dict:
    ch = d[d.churn == 1]
    e90 = _signed_up_by(d, as_of, 90)
    w90 = e90[(e90.churn == 1) & (e90.tenure_days <= 90)]
    mon, ann = d[d.plan_type == "monthly"], d[d.plan_type == "annual"]
    ren = _signed_up_by(ann, as_of, 365)
    nr = ren[ren.tenure_days < 365]
    return {"customers": len(d), "total": total, "churned": len(ch), "churnRate": rate(len(ch), len(d)), "n90": len(e90),
            "churn90": rate(len(w90), len(e90)), "nMonthly": len(mon), "nAnnual": len(ann),
            "monthlyRate": rate(int((mon.churn == 1).sum()), len(mon)), "annualRate": rate(int((ann.churn == 1).sum()), len(ann)),
            "renewN": len(ren), "nonRenewRate": rate(len(nr), len(ren)),
            "medianTenure": float(ch.tenure_days.median()) if len(ch) else None}


def seg_rows(d: pd.DataFrame, dim: str, as_of: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for g, v in d.groupby(dim):
        ch = int(v.churn.sum())
        e = _signed_up_by(v, as_of, 90)
        w = int(((e.churn == 1) & (e.tenure_days <= 90)).sum())
        lo, hi = wilson(ch, len(v))
        rows.append({"group": g, "customers": len(v), "churned": ch, "rate": ch / len(v), "lo": lo, "hi": hi,
                     "churn90": w / len(e) if len(e) else None, "n90": len(e)})
    cols = ["group", "customers", "churned", "rate", "lo", "hi", "churn90", "n90"]
    return pd.DataFrame(rows, columns=cols).sort_values("rate", ascending=False).reset_index(drop=True)


def hazard(d: pd.DataFrame, plan: str) -> pd.DataFrame:
    """Of customers still subscribed at the start of each 30-day month of life, the share who cancel in it (censored count half)."""
    t, c = d.tenure_days.to_numpy(), d.churn.to_numpy()
    out = []
    for k in range(18):
        lo, hi = 30 * k, 30 * k + 30
        at_risk = t >= lo
        inside = at_risk & (t < hi)
        ev, ce = int((inside & (c == 1)).sum()), int((inside & (c == 0)).sum())
        eff = int(at_risk.sum()) - ce / 2
        out.append({"month": k + 1, "type": plan, "atRisk": int(at_risk.sum()), "events": ev, "hazard": ev / eff if eff >= T.display.hazard_min_at_risk else None})
    return pd.DataFrame(out)


def km_curve(d: pd.DataFrame) -> pd.DataFrame:
    s = d.sort_values("tenure_days")
    n, surv = len(s), 1.0
    pts = [(0, 1.0)]
    for t, g in s.groupby("tenure_days", sort=True):
        ev = int((g.churn == 1).sum())
        if ev:
            surv *= 1 - ev / n
            pts.append((int(t), surv))
        n -= len(g)
    return pd.DataFrame(pts, columns=["t", "s"])


def surv_at(pts: pd.DataFrame, t: float):
    if pts.empty:
        return None
    return float(pts[pts.t <= t].s.iloc[-1])


def km_groups(d: pd.DataFrame, dim: str) -> dict[str, tuple[int, pd.DataFrame]]:
    return {g: (len(v), km_curve(v)) for g, v in sorted(d.groupby(dim)) if len(v) >= T.display.min_group}


def km_summary(d: pd.DataFrame) -> dict:
    pts = km_curve(d)
    max_t = d.tenure_days.max() if len(d) else 0

    def at(t):
        return surv_at(pts, t) if len(d) and max_t >= t else None
    return {"s30": at(30), "s90": at(90), "s180": at(180), "s365": at(365)}


def reasons(all_d: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    base, now = _stated(all_d), _stated(cur)
    if now.empty:
        return pd.DataFrame(columns=["reason", "count", "share", "baseShare"])
    bs = base.reason.value_counts() / len(base)
    cs = now.reason.value_counts()
    out = pd.DataFrame({"reason": [label(k) for k in cs.index], "count": cs.values, "share": cs.values / len(now),
                        "baseShare": [float(bs.get(k, 0)) for k in cs.index]})
    return out.sort_values("share", ascending=False).reset_index(drop=True)


def reason_meta(cur: pd.DataFrame) -> dict:
    ch, st = cur[cur.churn == 1], _stated(cur)
    top = st.reason.value_counts()
    return {"churners": len(ch), "stated": len(st), "unknown": len(ch) - len(st),
            "topReason": label(top.index[0]) if len(top) else None, "topShare": float(top.iloc[0] / len(st)) if len(top) else None}


def _mature(d: pd.DataFrame, as_of: pd.Timestamp | None) -> pd.DataFrame:
    """Signup months are only comparable when every signup has had 60 days to cancel."""
    return d if as_of is None else _signed_up_by(d, as_of, 60)


def cohorts(d: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    rows = []
    for m, v in _mature(d, as_of).groupby(d.signup_date.dt.strftime("%Y-%m")):
        rows.append({"month": m, "customers": len(v), "churn60": int(((v.churn == 1) & (v.tenure_days <= 60)).sum()) / len(v)})
    return pd.DataFrame(rows, columns=["month", "customers", "churn60"])


def cohort_summary(d: pd.DataFrame, as_of: pd.Timestamp | None = None) -> dict | None:
    d = _mature(d, as_of)
    ms = []
    for m, v in d.groupby(d.signup_date.dt.strftime("%Y-%m")):
        if len(v) >= T.display.min_cohort_signups:
            ms.append((m, int(((v.churn == 1) & (v.tenure_days <= 60)).sum()) / len(v)))
    if not ms:
        return None
    lo = min(ms, key=lambda x: x[1])
    hi = max(ms, key=lambda x: x[1])
    return {"lowRate": lo[1], "lowMonth": lo[0], "highRate": hi[1], "highMonth": hi[0],
            "overall60": rate(int(((d.churn == 1) & (d.tenure_days <= 60)).sum()), len(d))}


def annual_hist(d_any_type: pd.DataFrame) -> pd.DataFrame:
    a = d_any_type[(d_any_type.plan_type == "annual") & (d_any_type.churn == 1)]
    return pd.DataFrame([{"from": s, "to": s + 15, "count": int(((a.tenure_days >= s) & (a.tenure_days < s + 15)).sum())}
                         for s in range(0, 540, 15)])


def annual_phase(d_any_type: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    e = _signed_up_by(d_any_type[d_any_type.plan_type == "annual"], as_of, 365)
    parts = [("Canceled before day 300", int(((e.churn == 1) & (e.tenure_days < 300)).sum())),
             ("Canceled between day 300 and 365", int(((e.churn == 1) & (e.tenure_days >= 300) & (e.tenure_days < 365)).sum())),
             ("Still subscribed at day 365", int((e.tenure_days >= 365).sum()))]
    return pd.DataFrame([{"phase": p, "customers": n, "share": rate(n, len(e))} for p, n in parts])


def annual_summary(d_any_type: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    a = d_any_type[d_any_type.plan_type == "annual"]
    ch = a[a.churn == 1]
    h300, e = _signed_up_by(a, as_of, 300), _signed_up_by(a, as_of, 365)
    return {"churners": len(ch), "preShare": rate(int(((ch.tenure_days >= 300) & (ch.tenure_days <= 365)).sum()), len(ch)),
            "early300": rate(int(((h300.churn == 1) & (h300.tenure_days < 300)).sum()), len(h300)), "eligible": len(e),
            "nonRenew": rate(int((e.tenure_days < 365).sum()), len(e)), "renewed": rate(int((e.tenure_days >= 365).sum()), len(e))}


def flow_rows(d: pd.DataFrame, start: pd.Timestamp, as_of: pd.Timestamp) -> pd.DataFrame:
    """New, canceled and active customers by calendar month. Rates use everyone subscribed at any point in the month."""
    new_by = d.signup_date.dt.strftime("%Y-%m").value_counts()
    ch = d[d.churn == 1]
    out_by = (ch.signup_date + pd.to_timedelta(ch.tenure_days, unit="D")).dt.strftime("%Y-%m").value_counts()
    months = pd.period_range(start.to_period("M"), as_of.to_period("M"), freq="M").strftime("%Y-%m")
    rows, active = [], 0
    for key in months:
        n, c = int(new_by.get(key, 0)), int(out_by.get(key, 0))
        exposed = active + n
        active += n - c
        rows.append({"month": key, "joined": n, "left": c, "active": active, "exposed": exposed, "rate": c / exposed if exposed >= T.display.min_month_customers else None})
    return pd.DataFrame(rows)


def flow_summary(f: pd.DataFrame) -> dict | None:
    if f.empty or not f.active.max():
        return None
    pk = f.loc[f.active.idxmax()]
    last = f.iloc[-1]
    rr = f[f.rate.notna()]
    return {"peakActive": int(pk.active), "peakMonth": pk.month, "lastLeft": int(last.left), "lastMonth": last.month,
            "lastActive": int(last.active), "rateAvg": float(rr.left.sum() / rr.exposed.sum()) if len(rr) else None,
            "rateMin": float(rr.rate.min()) if len(rr) else None, "rateMax": float(rr.rate.max()) if len(rr) else None,
            "rateLast": None if pd.isna(last.rate) else float(last.rate)}


def headline(d: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    """The figures quoted in the lede, the focus cards and the findings list: all customers, no filters."""
    k = kpi_row(d, len(d), as_of)
    ann_ch = d[(d.plan_type == "annual") & (d.churn == 1)]
    k["annualPreShare"] = rate(int(((ann_ch.tenure_days >= 300) & (ann_ch.tenure_days <= 365)).sum()), len(ann_ch))
    mon = d[d.plan_type == "monthly"]
    k["monthlyEarly"] = float(hazard(mon, "monthly").hazard.iloc[:3].astype(float).mean())
    sm = surv_at(km_curve(mon), 365)
    k["monthlyChurn365"] = None if sm is None else 1 - sm
    by_ch = []
    for g, v in d.groupby("acquisition_channel"):
        e = _signed_up_by(v, as_of, 90)
        by_ch.append((g, rate(int(((e.churn == 1) & (e.tenure_days <= 90)).sum()), len(e))))
    by_ch.sort(key=lambda x: -x[1])
    k["topChannel"], k["topChannel90"] = label(by_ch[0][0]), by_ch[0][1]
    k["lowChannel"], k["lowChannel90"] = label(by_ch[-1][0]), by_ch[-1][1]
    st = _stated(d).reason.value_counts()
    k["topReason"], k["topReasonShare"] = label(st.index[0]), float(st.iloc[0] / st.sum())
    for key, col in (("tier", "plan_tier"), ("age", "age_group")):
        rr = d.groupby(col).churn.mean()
        k[key + "Min"], k[key + "Max"] = float(rr.min()), float(rr.max())
    promo = d[d.acquisition_channel == "promo_offer"]
    pe = _signed_up_by(promo, as_of, 90)
    k["promo90"] = rate(int(((pe.churn == 1) & (pe.tenure_days <= 90)).sum()), len(pe))
    ps = _stated(promo)
    k["promoTooExpensive"] = rate(int((ps.reason == "too_expensive").sum()), len(ps))
    return k


# ----------------------------------------------------------------------------- retention

def prepare_actions(a: pd.DataFrame) -> pd.DataFrame:
    a = a.copy()
    a["customer_id"] = a.customer_id.astype(str)
    for c in ("reason_1", "reason_2", "reason_3"):
        a[c] = a[c].fillna("")
    return a


def playbook_map(pb: pd.DataFrame) -> dict[str, dict]:
    return {r.key: {"key": r.key, "kind": r.kind, "title": r.title, "summary": r.summary, "confidence": r.confidence, "avoid": r.avoid,
                    "steps": [s for s in str(r.steps).split("|") if s]} for r in pb.itertuples()}


def base_rate(a: pd.DataFrame):
    """Overall past 90-day cancel rate: situations split the same snapshots, so the weighted average is the overall rate."""
    s = a[a.situation_rate.notna()].drop_duplicates("situation")
    n = s.situation_n.sum()
    return float((s.situation_rate * s.situation_n).sum() / n) if n else None


def r_summary(a: pd.DataFrame) -> dict | None:
    sc = a[a.risk_score.notna()]
    if sc.empty:
        return None
    top = sc[sc.risk_band == BANDS[3]]
    exp, top_exp = sc.risk_score.sum(), top.risk_score.sum()
    return {"customers": len(a), "scored": len(sc), "review": len(a) - len(sc), "expected": float(exp), "avg": float(exp / len(sc)),
            "topN": len(top), "topShare": len(top) / len(sc), "topExp": float(top_exp), "topExpShare": float(top_exp / exp)}


def r_bands(a: pd.DataFrame) -> pd.DataFrame:
    sc = a[a.risk_score.notna()]
    rows = []
    for b in BANDS:
        v = sc[sc.risk_band == b]
        rows.append({"band": b, "customers": len(v), "avg": float(v.risk_score.mean()) if len(v) else None,
                     "expected": float(v.risk_score.sum()), "annual": int((v.plan_type == "annual").sum()),
                     "monthly": int((v.plan_type == "monthly").sum())})
    return pd.DataFrame(rows)


def r_sit(a: pd.DataFrame, pb: dict) -> pd.DataFrame:
    rows = []
    for k, v in a.groupby("situation"):
        sc = v[v.risk_score.notna()]
        p = pb.get(k, {})
        rows.append({"key": k, "title": p.get("title", k), "confidence": p.get("confidence", ""),
                     "firstStep": (p.get("steps") or [""])[0], "customers": len(v),
                     "avg": float(sc.risk_score.mean()) if len(sc) else None, "expected": float(sc.risk_score.sum()),
                     "top": int((sc.risk_band == BANDS[3]).sum()),
                     "pastRate": None if pd.isna(v.situation_rate.iloc[0]) else float(v.situation_rate.iloc[0]),
                     "pastN": None if pd.isna(v.situation_n.iloc[0]) else int(v.situation_n.iloc[0])})
    out = pd.DataFrame(rows)
    out["_review"] = out.key == "review"
    return out.sort_values(["_review", "expected"], ascending=[True, False]).drop(columns="_review").reset_index(drop=True)


def r_queue(a: pd.DataFrame, pb: dict, sit: str = "", n: int = 25) -> tuple[pd.DataFrame, int]:
    v = a[a.situation == sit] if sit else a
    matching = len(v)
    v = v.sort_values("tenure_days", ascending=False) if sit == "review" else v[v.risk_score.notna()].sort_values("risk_score", ascending=False)
    v = v.head(n)

    def reason(r):
        fl = [x for x, f in (("tickets", r.flag_tickets), ("promo", r.flag_promo)) if f == 1]
        return r.reason_1 + (f" ({' + '.join(fl)})" if fl else "")
    out = pd.DataFrame({"customer_id": v.customer_id, "plan": v.plan_type.map(label), "day": v.tenure_days, "score": v.risk_score,
                        "band": v.risk_band, "situation": [pb.get(s, {}).get("title", s) for s in v.situation],
                        "reason": [reason(r) for r in v.itertuples()]})
    return out.reset_index(drop=True), matching


def customer_view(a: pd.DataFrame, pbm: dict, cid: str) -> dict | None:
    m = a[a.customer_id == str(cid).strip()]
    if m.empty:
        return None
    r = m.iloc[0]
    p, tx, pr = pbm.get(r.situation, {}), pbm.get("flag_tickets", {}), pbm.get("flag_promo", {})
    scored = bool(pd.notna(r.risk_score))
    same = a[(a.situation == r.situation) & a.risk_score.notna()].sort_values("risk_score", ascending=False)
    rank = list(same.customer_id).index(r.customer_id) + 1 if scored else None
    base = base_rate(a)
    peers = a[(a.plan_type == r.plan_type) & a.workouts_recent.notna()]
    timing = ""
    if r.situation in ("renewal_low", "renewal_ok"):
        d = 300 - r.tenure_days
        timing = (f"{int(d)} days until day 300, when most annual cancellations begin. Reach out before then." if d > 0 else
                  f"Already past day 300 (day {int(r.tenure_days)}). Most annual cancellations happen between day 300 and day 365, "
                  "so reach out now.")
    elif r.situation == "early":
        timing = f"Day {int(r.tenure_days)} of the first 100 days, when most monthly cancellations happen."
    elif r.situation == "review":
        timing = "No usage has been recorded since the signup month."
    if not scored:
        priority = "Check the account first"
    elif r.risk_band == BANDS[3]:
        priority = "High: contact this week"
    elif r.risk_band == BANDS[2]:
        priority = "Medium: contact within two weeks"
    elif r.risk_band == BANDS[1]:
        priority = "Low: keep an eye on it"
    else:
        priority = "None needed now"

    def nz(v):
        return None if pd.isna(v) else float(v)
    return {"id": r.customer_id, "plan": label(r.plan_type), "tier": label(r.plan_tier), "channel": label(r.acquisition_channel).lower(),
            "signup": r.signup_month, "tenure": int(r.tenure_days), "scored": scored, "review": r.situation == "review",
            "score": nz(r.risk_score), "band": r.risk_band, "riskerThan": nz(r.risk_pct), "status": r.status, "priority": priority,
            "sit": r.situation, "sitTitle": p.get("title", r.situation), "sitSummary": p.get("summary", ""),
            "sitConfidence": p.get("confidence", ""), "steps": p.get("steps", []), "avoid": p.get("avoid", ""),
            "sitRate": nz(r.situation_rate), "sitN": nz(r.situation_n), "baseRate": base,
            "rateMultiple": (r.situation_rate / base) if pd.notna(r.situation_rate) and base else None,
            "w3": nz(r.workouts_recent), "wAll": nz(r.workouts_since_signup), "trend": nz(r.trend), "cls": nz(r.classes_recent),
            "tix": nz(r.tickets_3m), "typicalW3": float(peers.workouts_recent.median()) if len(peers) else None,
            "trendText": "Not enough history" if pd.isna(r.trend) else f"{'+' if r.trend > 0 else ''}{r.trend:.1f} vs the 3 months before",
            "fTix": r.flag_tickets == 1, "tixTitle": tx.get("title", ""), "tixSummary": tx.get("summary", ""),
            "tixSteps": tx.get("steps", []), "tixAvoid": tx.get("avoid", ""), "fPromo": r.flag_promo == 1,
            "promoTitle": pr.get("title", ""), "promoSummary": pr.get("summary", ""), "promoSteps": pr.get("steps", []),
            "promoAvoid": pr.get("avoid", ""), "reasons": [x for x in (r.reason_1, r.reason_2, r.reason_3) if x], "rank": rank,
            "nSame": len(same), "timing": timing,
            "rankText": f"#{rank} of {len(same)} scored customers in this situation" if scored else ""}


def customer_usage(usage: pd.DataFrame, signup_month: str, as_of: pd.Timestamp) -> pd.DataFrame:
    """Last 12 months since signup, with a 'present' flag so months with no recorded usage show as gaps."""
    by = usage.set_index("month") if len(usage) else usage
    rows = []
    for m in pd.period_range(as_of.to_period("M") - 11, as_of.to_period("M"), freq="M").strftime("%Y-%m"):
        if m < signup_month:
            continue
        u = by.loc[m] if len(usage) and m in by.index else None
        rows.append({"month": m, "present": u is not None, "workouts": None if u is None else float(u.workouts),
                     "classes": None if u is None else float(u.classes), "tickets": None if u is None else float(u.tickets),
                     "peer": None if u is None or pd.isna(u.peer_workouts) else float(u.peer_workouts)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- formatting

def fmt(v, kind: str = "text") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if kind == "text":
        return str(v)
    return {"pct0": f"{v:.0%}", "pct1": f"{v:.1%}", "int": f"{v:,.0f}", "d0": f"{v:.0f}", "d1": f"{v:.1f}"}[kind]
