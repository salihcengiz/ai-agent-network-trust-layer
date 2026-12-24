"""The Streamlit dashboard renders without errors for each scenario."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file("../dashboard/app.py", default_timeout=180)
    at.run()
    return at


def test_default_view(app):
    assert not app.exception
    assert len(app.metric) == 4
    assert app.metric[0].label == "Honest goodput under attack (ATEL)"
    assert len(app.dataframe) == 1


@pytest.mark.parametrize("scenario", ["Reputation farming", "Credential abuse"])
def test_other_scenarios(app, scenario):
    app.sidebar.radio[0].set_value(scenario).run()
    assert not app.exception


def test_extreme_settings_run(app):
    app.sidebar.radio[0].set_value("Sybil flood")
    sliders = {s.label: s for s in app.sidebar.slider}
    sliders["FREE threshold"].set_value(0.55)
    sliders["REJECT threshold"].set_value(0.45)
    toggles = {t.label: t for t in app.sidebar.toggle}
    toggles["ML reputation updates"].set_value(False).run()
    assert not app.exception
    assert not app.error
