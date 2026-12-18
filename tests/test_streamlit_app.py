"""Test giao diện Streamlit bằng AppTest (không cần trình duyệt).

Cần file data/processed/test_scored.parquet do `python -m src.train` tạo ra; chưa có thì bỏ qua.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_FILE = str(ROOT / "app" / "streamlit_app.py")
SCORED_PATH = ROOT / "data" / "processed" / "test_scored.parquet"

pytestmark = pytest.mark.skipif(not SCORED_PATH.exists(), reason="Chưa chạy python -m src.train")


@pytest.fixture
def app():
    at = AppTest.from_file(APP_FILE, default_timeout=120)
    at.run()
    assert not at.exception
    return at


def test_app_has_two_tabs(app):
    assert [tab.label for tab in app.tabs] == ["Kết quả", "Làm trưởng phòng"]


def test_slider_changes_k(app):
    app.slider[0].set_value(200).run()
    assert not app.exception


def test_new_round_button(app):
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["game_seed"] == 1
