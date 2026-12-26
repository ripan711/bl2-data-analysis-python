"""The public version opens the synthetic data by itself and reads nothing else."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("BL2_ONLINE", "0")  # restored after the test
    return AppTest.from_file(str(ROOT / "dashboard" / "online.py"), default_timeout=180).run()


def test_opens_by_itself(app):
    assert not app.exception
    assert app.session_state["data"].source["runs_per_series"] == 100
    before = app.session_state["data"].events
    other = AppTest.from_file(str(ROOT / "dashboard" / "online.py"), default_timeout=180).run()
    assert other.session_state["data"].events is before  # one copy for all visitors
    assert other.session_state["data"].runs is not app.session_state["data"].runs


def test_no_files_of_the_server(app):
    app.switch_page("views/files.py").run()
    assert not app.exception and not app.text_input and not app.button
    app.switch_page("views/export.py").run()
    assert not app.exception and "save_analysis" not in [b.key for b in app.button]
