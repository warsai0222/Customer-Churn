"""Churn risk platform: entry point. Pages read only from the gold layer."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # hosted runs do not pip-install the project itself
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Hosted: Streamlit only exposes secrets as environment variables once st.secrets is first read, and the settings are read when
# `common` is imported. Copy them across first. With no secrets file (local use) this does nothing.
import logging
import os

try:
    _names = list(st.secrets)
    for _k in _names:
        if isinstance(st.secrets[_k], str) and not os.environ.get(_k):
            os.environ[_k] = st.secrets[_k]
    # Names only, never values: lets the owner see in the server log whether the secrets arrived.
    logging.getLogger("churn.app").warning("secrets visible to the app: %s | DATABASE_URL set: %s", sorted(map(str, _names)), bool(os.environ.get("DATABASE_URL")))
except Exception as _exc:  # noqa: BLE001  (no secrets file locally; on a host this line says why they did not load)
    logging.getLogger("churn.app").warning("could not read secrets (%s) | DATABASE_URL set: %s", type(_exc).__name__, bool(os.environ.get("DATABASE_URL")))

import common
from churn import dashboard as D

st.set_page_config(page_title="Subscription churn dashboard", page_icon="📉", layout="wide")
common.inject_css()
common.require_gold()

d = common.customers()
AS_OF = common.as_of()
k = D.headline(d, AS_OF)
st.markdown("<p class='kicker' style='text-transform:uppercase;letter-spacing:.08em;font-size:12px;opacity:.6;margin:0'>Subscription analytics &middot; practice dataset</p><span class='ttl'>Subscription churn dashboard</span>"
            f"<p class='lede'>Of {common.b(k['customers'], 'int')} customers, {common.b(k['churnRate'], 'pct1')} have canceled. "
            f"Monthly plans lose {common.b(k['monthlyRate'], 'pct1')} of their customers and annual plans {common.b(k['annualRate'], 'pct1')}.</p>",
            unsafe_allow_html=True)

pages = [st.Page("views/overview.py", title="Overview", default=True),
         st.Page("views/retention.py", title="Retention"),
         st.Page("views/model.py", title="Model"),
         st.Page("views/upload.py", title="Monthly update")]
st.navigation(pages, position="top").run()

st.markdown(f"<p class='foot'>Data covers signups from {d.signup_date.min():%b %Y} to {d.signup_date.max():%b %Y}, observed to {common.dfmt(AS_OF)}. "
            "Source: Data Career School customer churn practice dataset.</p>", unsafe_allow_html=True)
