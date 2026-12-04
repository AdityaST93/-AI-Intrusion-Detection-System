from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "dashboard.py")


def test_dashboard_renders_without_error():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert at.metric[0].label == "Connections"


def test_dashboard_hybrid_off_and_low_threshold():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.slider[0].set_value(0.2).run()
    assert not at.exception
