"""The public version opens the synthetic data by itself and reads nothing else."""

from pathlib import Path

import pytest
from streamlit.runtime.context import ContextProxy
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("BL2_ONLINE", "0")  # restored after the test
    monkeypatch.setattr(ContextProxy, "headers", {"Host": "a browser"})
    return AppTest.from_file(str(ROOT / "dashboard" / "online.py"), default_timeout=180).run()


def test_opens_by_itself(app, monkeypatch):
    assert not app.exception
    assert app.session_state["data"].source["runs_per_series"] == 100
    before = app.session_state["data"].events
    other = AppTest.from_file(str(ROOT / "dashboard" / "online.py"), default_timeout=180).run()
    assert other.session_state["data"].events is before  # one copy for all visitors
    assert other.session_state["data"].runs is not app.session_state["data"].runs
    monkeypatch.setattr(ContextProxy, "headers", {})  # a test of the server, without a browser
    check = AppTest.from_file(str(ROOT / "dashboard" / "online.py")).run()
    assert not check.exception and "data" not in check.session_state


def test_no_files_of_the_server(app):
    app.switch_page("views/files.py").run()
    assert not app.exception and not app.text_input and not app.button
    app.switch_page("views/tables.py").run()
    assert not app.exception and not app.button(key="make_table").disabled
    app.selectbox(key="w:table_series:").set_value("all").run()
    assert not app.exception and app.button(key="make_table").disabled  # too large for the server
    app.switch_page("views/export.py").run()
    assert not app.exception and "save_analysis" not in [b.key for b in app.button]
