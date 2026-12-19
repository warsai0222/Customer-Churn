"""Settings and access rules that only matter when the app runs online."""
import importlib

import pytest

from churn import config


def _fresh(monkeypatch, **env):
    for k in ("DATABASE_URL", "UPLOAD_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    config.settings.cache_clear()
    return importlib.reload(config)


@pytest.mark.parametrize("given", ["postgres://u:p@h/db?sslmode=require", "postgresql://u:p@h/db?sslmode=require",
                                   "postgresql+psycopg://u:p@h/db?sslmode=require"])
def test_database_url_is_normalised_for_psycopg(monkeypatch, given):
    c = _fresh(monkeypatch, DATABASE_URL=given)
    assert c.settings().db_url == "postgresql+psycopg://u:p@h/db?sslmode=require"
    assert c.hosted()


def test_local_settings_use_the_docker_database(monkeypatch):
    c = _fresh(monkeypatch)
    assert not c.hosted() and "localhost" in c.settings().db_url


def _upload_page(monkeypatch, **env):
    from streamlit.testing.v1 import AppTest
    for k in ("DATABASE_URL", "UPLOAD_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from pathlib import Path
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "Home.py"), default_timeout=120).run()
    return at.switch_page("views/upload.py").run()


@pytest.mark.db
def test_upload_page_asks_for_the_password(monkeypatch):
    at = _upload_page(monkeypatch, UPLOAD_PASSWORD="s3cret")
    assert not at.exception and len(at.text_input) == 1 and not at.file_uploader
    at.text_input[0].set_value("wrong").run()
    assert not at.file_uploader
    at.text_input[0].set_value("s3cret").run()
    assert not at.exception and len(at.file_uploader) == 2


@pytest.mark.db
def test_secrets_reach_the_settings_before_they_are_read():
    """Hosted bug: Streamlit exposes secrets as env vars only once st.secrets is read, after the settings had been built."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    code = f'''
from streamlit.testing.v1 import AppTest
at = AppTest.from_file({str(root / "app" / "Home.py")!r}, default_timeout=120)
at.secrets["DATABASE_URL"] = "postgres://churn:churn_dev_password@localhost:5433/churn_dw"
at.run()
assert not at.exception and not at.error, [e.value for e in at.error]
'''
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240, check=False,
                       env={**os.environ, "POSTGRES_PORT": "1", "DATABASE_URL": ""})
    assert r.returncode == 0, r.stderr[-500:]
