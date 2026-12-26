"""Headless smoke tests for the Streamlit dashboard.

Uses ``streamlit.testing.v1.AppTest`` to execute ``app.py`` in a real script
runner, so layout errors, widget-key clashes and inference failures surface in
CI rather than in the demo.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FEATURE_NAMES  # noqa: E402
from model import bundle_exists  # noqa: E402

APP_PATH = PROJECT_ROOT / "app.py"

pytestmark = pytest.mark.skipif(
    not APP_PATH.exists(), reason="app.py not present"
)


@pytest.fixture(scope="module")
def app():
    from streamlit.testing.v1 import AppTest

    runner = AppTest.from_file(str(APP_PATH), default_timeout=180)
    runner.run()
    return runner


def test_app_renders_without_exception(app):
    assert not app.exception, [str(e) for e in app.exception]


def test_app_reports_no_error_state(app):
    assert not app.error, [str(e) for e in app.error]


def test_all_ten_parameters_are_present(app):
    keys = {slider.key for slider in app.slider}
    for name in FEATURE_NAMES:
        assert f"feat_{name}" in keys, f"missing sidebar slider for {name}"


def test_sidebar_sliders_are_bounded_by_the_spec(app):
    from config import FEATURES

    sidebar = {slider.key: slider for slider in app.sidebar.slider}
    for name, spec in FEATURES.items():
        slider = sidebar[f"feat_{name}"]
        assert slider.min == pytest.approx(spec["minimum"])
        assert slider.max == pytest.approx(spec["maximum"])


def test_context_selectors_are_rendered(app):
    labels = {select.label for select in app.selectbox}
    assert {"Region", "Season", "Soil type", "Irrigation system"} <= labels


@pytest.mark.skipif(not bundle_exists(), reason="requires a trained model bundle")
def test_five_dashboard_tabs_render(app):
    assert len(app.tabs) == 5


@pytest.mark.skipif(not bundle_exists(), reason="requires a trained model bundle")
def test_stressed_profile_still_renders(app):
    app.session_state["feat_soil_moisture"] = 8.0
    app.session_state["feat_rainfall"] = 12.0
    app.session_state["feat_soil_ph"] = 4.1
    app.session_state["feat_ndvi"] = 0.09
    app.run()
    assert not app.exception, [str(e) for e in app.exception]


@pytest.mark.skipif(not bundle_exists(), reason="requires a trained model bundle")
def test_preset_button_applies_a_profile(app):
    reset = [button for button in app.button if button.key == "preset_0"]
    assert reset, "expected a preset button in the sidebar"
    reset[0].click().run()
    assert not app.exception, [str(e) for e in app.exception]


@pytest.mark.skipif(not bundle_exists(), reason="requires a trained model bundle")
def test_region_change_keeps_the_dashboard_stable(app):
    region = app.selectbox[0]
    region.set_value("Western Arid").run()
    assert not app.exception, [str(e) for e in app.exception]


@pytest.mark.skipif(not bundle_exists(), reason="requires a trained model bundle")
def test_monte_carlo_simulation_runs(app):
    run = [button for button in app.button if button.key == "mc_run"]
    assert run, "expected the Monte Carlo run button"
    run[0].click().run()
    assert not app.exception, [str(e) for e in app.exception]
    assert not app.error, [str(e) for e in app.error]
    scored = app.session_state["mc_result"]
    assert len(scored) == 600
    assert scored["yield_attainment"].between(0.0, 1.3).all()


@pytest.mark.skipif(not bundle_exists(), reason="requires a trained model bundle")
def test_committing_a_run_populates_the_audit_log(app):
    commit = [button for button in app.button if button.key == "commit_run"]
    assert commit, "expected the audit commit button"
    commit[0].click().run()
    assert not app.exception, [str(e) for e in app.exception]
    assert not app.error, [str(e) for e in app.error]

    history = app.session_state["history"]
    assert len(history) >= 1
    assert history[0].risk_level in {"Low", "Moderate", "High"}


@pytest.mark.skipif(not bundle_exists(), reason="requires a trained model bundle")
def test_audit_log_can_be_cleared(app):
    clear = [button for button in app.button if button.key == "clear_history"]
    assert clear, "expected the clear-history button"
    clear[0].click().run()
    assert not app.exception, [str(e) for e in app.exception]
    assert app.session_state["history"] == []
