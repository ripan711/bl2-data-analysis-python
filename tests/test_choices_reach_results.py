"""Every choice must reach every result that depends on it, and no other result."""

import json

import numpy as np
import pytest
from test_dashboard import app, choose, fail_on_error, go, headline, open_files, press, widget  # noqa: F401

COUNT, BANDS, NEUTRON, RATIO, LIFE = "count", "bands", "neutron", "ratio", "life"


def results(at) -> dict[str, tuple]:
    """Numbers of the series on screen and the lifetime, taken from the pages."""
    go(at, "protons")
    cells = {m.label.split(" (in")[0]: m.value for m in at.metric}
    out = {COUNT: (cells["Signal / background window"], cells["Poisson corrected"]),
           BANDS: (cells["Direct count"],)}
    go(at, "monitor")
    out[NEUTRON] = (at.metric[0].value,)
    go(at, "overview")
    out[RATIO] = (at.metric[0].value,)
    go(at, "lifetime")
    out[LIFE] = tuple(m.value for m in at.metric[:3])
    # The numbers at the top of the page are the same ones.
    top = headline(at)
    assert top["Neutron lifetime"].replace(",", "") == out[LIFE][0]
    assert top["Neutrons, alphas + tritons"]
    return out


# page, widget, label, new value, results that must change
TIMING = {COUNT, BANDS, RATIO, LIFE}
CASES = [
    ("protons", "number_input", "Signal from", 35.0, TIMING),
    ("protons", "number_input", "to", 60.0, TIMING),
    ("protons", "number_input", "Background from", 70.0, TIMING),
    ("protons", "number_input", "to ", 120.0, TIMING),
    ("protons", "selectbox", "Preset", "Selection from 2023", TIMING),
    # The first cut lies outside of the four bands, so the direct count stays.
    ("protons", "radio", "Apply the cut", "both", {COUNT, RATIO, LIFE}),
    ("protons", "radio", "Place the band", "fixed", {BANDS}),
    ("protons", "radio", "Place the band", "width", {BANDS}),
    ("protons", "number_input", "Lowest edge", 0.6, {BANDS}),
    ("protons", "number_input", "Number of bands", 1, {BANDS}),
    ("monitor", "number_input", "Background length", 1.5, {NEUTRON, RATIO, LIFE}),
    ("lifetime", "number_input", "Added to the trapping", 500.0, {RATIO, LIFE}),
    ("lifetime", "number_input", "Added to the monitor", 900.0, {RATIO, LIFE}),
    ("lifetime", "number_input", "Areal density", 41.0, {LIFE}),
    ("lifetime", "number_input", "Its uncertainty", 1.0, {LIFE}),
    ("lifetime", "number_input", "Ω / 4π", 4.4, {LIFE}),
    ("lifetime", "selectbox", "Deposit", "30-H5", {LIFE}),
    ("series", "radio", "Trap", "Mark III", {LIFE}),
    ("series", "radio", "Length of the central", "average", {LIFE}),
    ("series", "toggle", "Correct for the trap", True, {RATIO, LIFE}),
    ("overview", "radio", "Energy and time from", "trap", TIMING),
    ("overview", "radio", "Energy and time from", "gauss", {COUNT, BANDS, LIFE}),
    ("overview", "radio", "Count protons", "direct", {RATIO, LIFE}),
    ("overview", "selectbox", "Energy axis", "au", set()),
    ("overview", "selectbox", "Time axis", "bin", set()),
    ("overview", "selectbox", "Series on", 9103, {COUNT, BANDS, RATIO}),
]


def exact(at, kind, label):
    """The widget with this label, or the first one that holds it."""
    found = [w for w in getattr(at, kind) if w.label.split(" (")[0].rstrip("0123456789⁻³ ") ==
             label or w.label == label or w.label.startswith(label + " (")]
    return found[0] if found else widget(at, kind, label)


@pytest.mark.parametrize(("page", "kind", "label", "value", "changed"), CASES)
def test_choice_reaches_the_results(app, page, kind, label, value, changed):  # noqa: F811
    before = results(app)
    go(app, page)
    if label == "to ":
        found = next(w for w in app.number_input if w.label.startswith("to  ("))
    else:
        found = exact(app, kind, label)
    fail_on_error(found.set_value(value).run())
    after = results(app)
    if label == "Preset" or label.startswith("Signal"):
        changed = changed | {COUNT}
    for name in before:
        if value == "gauss" and name == RATIO:
            continue  # the two methods agree within the digits on the page
        if name in changed:
            assert after[name] != before[name], f"{label} does not reach {name}"
        else:
            assert after[name] == before[name], f"{label} changes {name}"


# Settings of the extraction: name on the page, new value, methods that must change.
EXTRACTION = [
    ("Search from sample", 700, {"spec", "gauss"}), ("Samples left out", 150, {"spec", "gauss"}),
    ("Samples on each side", 60, set()), ("Starting width", 40.0, {"gauss"}),
    ("Largest width", 92.0, {"gauss"}), ("Baseline from sample", 200, {"trap"}),
    ("Energy rise", 100, {"trap"}), ("Energy top", 40, {"trap"}), ("Time rise", 90, {"trap"}),
    ("Time top", 20, {"trap"}), ("Preamp decay", 500.0, {"trap"}),
    ("Crossing level", 50.0, {"trap"}),
]


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    import shutil

    from test_dashboard import ROOT

    place = tmp_path_factory.mktemp("few")
    for run in ("9107",):
        shutil.copytree(ROOT / "example_data" / "files" / run, place / run)
    return place


def columns(at, method):
    e = at.session_state["data"].events
    return e[[f"{method}_energy", f"{method}_time"]].to_numpy(float)


@pytest.mark.parametrize(("label", "value", "changed"), EXTRACTION)
def test_extraction_setting_reaches_the_events(small, label, value, changed):
    at = open_files(small)
    before = {m: columns(at, m) for m in ("spec", "gauss", "trap")}
    go(at, "extraction")
    widget(at, "number_input", label).set_value(value)
    press(at, "Use these settings")
    if any("Extract again" in b.label for b in at.button):
        press(at, "Extract again")
    assert not any("Extract again" in b.label for b in at.button)
    for m, old in before.items():
        same = np.allclose(columns(at, m), old, rtol=1e-6, equal_nan=True)
        assert same == (m not in changed), f"{label}: {m}"


def test_digitizer_values_need_no_new_extraction(app):  # noqa: F811
    """The example has no waveform files, but these values reach the results anyway."""
    go(app, "protons")
    old = widget(app, "number_input", "Signal from").value
    go(app, "extraction")
    widget(app, "number_input", "Trigger sample").set_value(266)
    widget(app, "number_input", "Spec amp range").set_value(10.0)
    press(app, "Use these settings")
    assert not app.warning
    go(app, "protons")
    assert widget(app, "number_input", "Signal from").value == pytest.approx(old - 1.0)
    go(app, "tables")
    text = json.dumps([t.value.to_dict() for t in app.dataframe[:1]], default=str)
    assert "spec_time_us" in text


def test_filter_time_reference(small):
    at = open_files(small)
    before = columns(at, "trap")
    go(at, "extraction")
    widget(at, "radio", "Time of the proton").set_value("maximum")
    press(at, "Use these settings")
    press(at, "Extract again")
    after = columns(at, "trap")
    assert np.allclose(after[:, 0], before[:, 0])
    assert np.allclose(after[:, 1] - before[:, 1], 59)
