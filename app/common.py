"""Shared pieces for the Streamlit pages: cached reads from the gold layer, styling, and small HTML helpers."""
from __future__ import annotations

import html
import logging

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from churn import dashboard as D
from churn import db, refresh
from churn.config import settings

S = settings()
C0, C1, REF = "#2563eb", "#e8741a", "#8c929d"      # blue, orange, reference grey
BAND_OPACITY = [0.35, 0.55, 0.78, 1.0]

CSS = """
<style>
.block-container{max-width:1760px;padding:4.5rem clamp(1rem,3vw,3.5rem) 3rem}
.cardrow{display:grid;gap:16px;margin-bottom:16px;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));align-items:stretch}
.ttl{display:block;margin:4px 0 8px;font-family:Georgia,serif;font-weight:400;font-size:34px;line-height:1.1}
.lede{margin:0 0 8px;font-size:18px;max-width:860px;line-height:1.45}
.sec{margin:0 0 12px;padding-top:30px;font-size:12px;letter-spacing:.08em;text-transform:uppercase;opacity:.6;font-weight:600}
.card{border:1px solid rgba(128,128,128,.28);border-radius:8px;padding:16px 18px;height:100%;box-sizing:border-box}
.card .lab{font-size:12px;letter-spacing:.06em;text-transform:uppercase;opacity:.6;margin:0 0 6px}
.card .big{font-family:Georgia,serif;font-size:34px;line-height:1.15;margin:0;font-variant-numeric:tabular-nums}
.card .big small{font-family:inherit;font-size:13px;opacity:.6}
.card .note{margin:8px 0 0;font-size:13px;opacity:.75;line-height:1.4}
.card .txt{margin:0;line-height:1.55;font-size:16px}
.sub{margin:2px 0 8px;font-size:13px;opacity:.7;line-height:1.4}
.insight{margin:14px 0 6px;padding:10px 12px;border-left:3px solid rgba(128,128,128,.4);font-size:14px;line-height:1.5}
.insight .tag{font-size:11px;letter-spacing:.08em;text-transform:uppercase;opacity:.6;margin-right:8px;font-weight:600}
.flag{margin-top:14px;padding:10px 12px;border-left:3px solid #d99a00;background:rgba(128,128,128,.07)}
.flag .lab{font-size:12px;letter-spacing:.06em;text-transform:uppercase;opacity:.7;margin:0 0 4px}
.avoid{margin:8px 0 0;line-height:1.5}
.findings{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:6px 40px}
.finding{display:grid;grid-template-columns:32px 1fr;gap:10px;line-height:1.5;margin-bottom:12px}
.finding .n{font-family:Georgia,serif;font-size:24px;opacity:.55;line-height:1.2}
.chip{display:inline-block;padding:1px 8px;border-left:3px solid rgba(128,128,128,.4);font-size:12px}
.foot{font-size:12px;opacity:.6;margin-top:24px}
</style>
"""


def dfmt(ts: pd.Timestamp) -> str:
    return f"{ts.day} {ts:%b %Y}"


def mon(ym: str) -> str:
    """'2025-10' -> 'Oct 2025' (leaves anything else unchanged)."""
    try:
        return pd.Timestamp(f"{ym}-01").strftime("%b %Y") if len(str(ym)) == 7 else str(ym)
    except ValueError:
        return str(ym)


def horizon_month(ts: pd.Timestamp) -> str:
    """The month the 90-day look-ahead ends in (31 Dec -> March)."""
    return f"{ts + pd.Timedelta(days=90):%B %Y}"


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def e(x) -> str:
    return html.escape(str(x))


def card(label: str, big: str = "", note: str = "", text: str = "") -> str:
    parts = [f"<div class='card'><p class='lab'>{e(label)}</p>"]
    if big:
        parts.append(f"<p class='big'>{big}</p>")
    if text:
        parts.append(f"<p class='txt'>{text}</p>")
    if note:
        parts.append(f"<p class='note'>{note}</p>")
    return "".join(parts) + "</div>"


def b(v, kind: str = "text") -> str:
    return f"<b>{e(D.fmt(v, kind))}</b>"


def insight(text: str, tag: str = "Insight") -> None:
    st.markdown(f"<p class='insight'><span class='tag'>{e(tag)}</span>{text}</p>", unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f"<p class='sec'>{e(title)}</p>", unsafe_allow_html=True)


def sub(text: str) -> None:
    st.markdown(f"<p class='sub'>{text}</p>", unsafe_allow_html=True)


def cards(items: list[str]) -> None:
    """One row of equal-height cards (a single HTML grid, so the cards stretch to the tallest one)."""
    st.markdown("<div class='cardrow'>" + "".join(items) + "</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data (gold layer only)

def gold_ready() -> bool:
    try:
        missing = [t for t in ("customers", "customer_actions", "action_playbook") if not db.table_exists("gold", t)]
        if missing:
            from sqlalchemy.engine import make_url
            u = make_url(S.db_url)
            logging.getLogger("churn.app").error("connected, but gold tables are missing: %s (database host=%s, db=%s)", missing, u.host, u.database)
        return not missing
    except SQLAlchemyError as exc:
        # Visitors see a friendly message; the cause goes to the server log (host only, never the password).
        from sqlalchemy.engine import make_url
        u = make_url(S.db_url)
        logging.getLogger("churn.app").error("gold tables unavailable: %s: %s (database host=%s, db=%s)", type(exc).__name__,
                                             str(exc).splitlines()[0][:200] if str(exc) else "", u.host, u.database)
        return False


def upload_unlocked() -> bool:
    """The upload page can overwrite the data, so it needs a password whenever it runs online.

    Set UPLOAD_PASSWORD in the host's secrets. Locally (no DATABASE_URL) and with no password set, the page stays open.
    A hosted app with no password set stays locked.
    """
    import hmac
    import os

    from churn.config import hosted

    pw = os.environ.get("UPLOAD_PASSWORD", "")
    if not pw:
        if hosted():
            st.info("Monthly updates are turned off on this site.")
            return False
        return True
    if st.session_state.get("upload_ok"):
        return True
    with st.container(border=True):
        st.subheader("Password needed")
        entered = st.text_input("Password to upload a new month of data", type="password", key="upload_pw")
        if entered and hmac.compare_digest(entered.encode(), pw.encode()):
            st.session_state["upload_ok"] = True
            st.rerun()
        elif entered:
            st.error("That password is not right.")
    return False


def require_gold() -> None:
    if not gold_ready():
        st.error("The dashboard data is not available right now. Please check back shortly.")
        st.stop()


@st.cache_data(ttl=600, show_spinner=False)
def as_of() -> pd.Timestamp:
    """The month-end the loaded data runs to: set by the latest monthly refresh, else the configured date."""
    return refresh.current_as_of() or S.as_of


@st.cache_data(ttl=600, show_spinner=False)
def customers() -> pd.DataFrame:
    return D.prepare(db.read_df("select * from gold.customers"))


@st.cache_data(ttl=600, show_spinner=False)
def actions() -> pd.DataFrame:
    return D.prepare_actions(db.read_df("select * from gold.customer_actions"))


@st.cache_data(ttl=600, show_spinner=False)
def playbook() -> dict:
    return D.playbook_map(db.read_df("select * from gold.action_playbook"))


@st.cache_data(ttl=600, show_spinner=False)
def usage_for(customer_id: str) -> pd.DataFrame:
    return db.read_df("select * from gold.customer_usage_monthly where customer_id = :c", c=int(customer_id))


@st.cache_data(ttl=600, show_spinner=False)
def model_tables() -> dict[str, pd.DataFrame]:
    names = ["model_card", "model_calibration_cv", "model_bands_cv", "model_calibration_forward", "model_bands_forward", "model_importance"]
    return {n: db.read_df(f"select * from gold.{n}") for n in names if db.table_exists("gold", n)}
