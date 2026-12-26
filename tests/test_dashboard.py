"""Press every control and check that numbers and plots follow it."""

import json
import re

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from bl2proton import counting as c  # noqa: E402
from bl2proton.settings import METHOD_NAMES, METHODS  # noqa: E402

PAGES = ["overview", "files", "series", "waveforms", "extraction", "spectra", "protons",
         "monitor", "deep", "stability", "lifetime", "tables", "editor", "calibration", "export"]
VIEWS = {
    "spectra": ["map", "three", "time", "energy", "peaks", "length", "methods"],
    "monitor": ["ratio", "rate", "regions", "ways", "inside", "protons"],
    "stability": ["end", "start", "cut", "runs", "ratio", "left"],
    "waveforms": ["one", "pile", "shape"],
    "deep": ["places", "changes", "flags", "methods", "outside"],
}


def fail_on_error(at):
    assert not at.exception, [e.message + "\n" + "\n".join(e.stack_trace) for e in at.exception]
    return at


def go(at, page):
    return fail_on_error(at.switch_page(f"views/{page}.py").run())


def widget(at, kind, text):
    found = [w for w in getattr(at, kind) if text in w.label]
    assert found, f"no {kind} with {text}: {[w.label for w in getattr(at, kind)]}"
    return found[0]


def choose(at, kind, text, value):
    return fail_on_error(widget(at, kind, text).set_value(value).run())


def press(at, text):
    button = next(b for b in at.button if text in b.label)
    return fail_on_error(button.click().run())


def plots(at):
    return [json.loads(e.proto.spec) for e in at.get("plotly_chart")]


def titles(at):
    return [re.sub("<[^>]+>", " ", f["layout"]["title"]["text"]) for f in plots(at)]


def metric(at, text):
    return next(m.value for m in at.metric if text in m.label)


def headline(at):
    """The large numbers at the top of the page, by their names."""
    text = next(h.proto.body for h in at.get("html") if "bl2-head" in h.proto.body)
    cards = re.findall(r"<small>(.*?)</small>.*?<strong[^>]*>(.*?)</strong>", text)
    return dict(cards)


@pytest.fixture()
def app():
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(at.run())
    return press(at, "Open the example data")


def open_files(folder=None, what="both", methods=METHODS, save=None):
    """Read files on the Read files page, as a person would do it."""
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(at.run())
    go(at, "files")
    if folder:
        choose(at, "text_input", "Folder with", str(folder))
    choose(at, "radio", "Read", what)
    if save:
        found = [w for w in at.text_input if w.label == "Folder"][0]
        fail_on_error(found.set_value(str(save)).run())
    else:
        choose(at, "toggle", "Save the analysis", False)
    if what != "neutron":
        choose(at, "multiselect", "Methods", list(methods))
    return press(at, "Read the files")


@pytest.fixture()
def raw_app():
    """The same example, extracted from the waveform files of its first runs."""
    return open_files()


@pytest.mark.parametrize("page", PAGES)
def test_page_without_data(page):
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60)
    fail_on_error(at.run())
    go(at, page)


@pytest.mark.parametrize("page", PAGES)
def test_every_choice_on_every_page(app, page):
    go(app, page)
    for method in METHODS:
        choose(app, "radio", "Energy and time from", method)
        for how in ("direct", "poisson"):
            choose(app, "radio", "Count protons from", how)
        for unit in ("au", "kev"):
            choose(app, "selectbox", "Energy axis", unit)
        for unit in ("bin", "sample", "us"):
            choose(app, "selectbox", "Time axis", unit)
        for series in (9101, 9104, 9107):
            choose(app, "selectbox", "Series on screen", series)
        assert not app.error


@pytest.mark.parametrize("method", METHODS)
def test_titles_and_labels_follow_the_choices(app, method):
    choose(app, "radio", "Energy and time from", method)
    choose(app, "selectbox", "Series on screen", 9103)
    choose(app, "selectbox", "Energy axis", "au")
    choose(app, "selectbox", "Time axis", "sample")
    go(app, "spectra")
    found, drawn = [], []
    for view in VIEWS["spectra"]:
        choose(app, "radio", "View", view)
        found += titles(app)
        drawn += plots(app)
    named = [t for t in found if "two methods" not in t and "one energy scale" not in t]
    assert len(named) == 6
    assert all(METHOD_NAMES[method] in t for t in named), found
    assert sum("Series 9103" in t for t in found) == 8
    for f in drawn:
        layout = f["layout"]
        frame = layout.get("scene", layout)
        words = [a.get("title", {}).get("text", "") for k, a in frame.items()
                 if re.match(r"[xyz]axis\d*$", k)]
        assert sum(bool(w) for w in words) >= 2, layout["title"]
        text = " ".join(words)
        assert "keV" not in text and "µs)" not in text.replace("0.1 µs)", "")


def test_same_numbers_on_every_page(app):
    for method in METHODS:
        choose(app, "radio", "Energy and time from", method)
        for how, label, top in (("poisson", "Poisson corrected", "Protons, timing spectrum"),
                                ("direct", "Direct count", "Protons, direct count")):
            choose(app, "radio", "Count protons from", how)
            go(app, "overview")
            protons = float(headline(app)[top].split(" ")[0].replace(",", ""))
            seconds = headline(app)["Neutron lifetime"]
            go(app, "protons")
            assert float(metric(app, label).split(" ")[0].replace(",", "")) == pytest.approx(
                protons, abs=0.51)
            go(app, "lifetime")
            assert metric(app, "Neutron lifetime") == seconds
            fit = plots(app)[0]
            box = " ".join(a["text"] for a in fit["layout"]["annotations"])
            assert seconds in box
            assert METHOD_NAMES[method] in titles(app)[0]


def test_counts_agree_with_a_direct_calculation(app):
    d = app.session_state["data"]
    for method in METHODS:
        choose(app, "radio", "Energy and time from", method)
        go(app, "protons")
        e = d.events[d.events["series"] == 9107]
        (a, b), (x, y) = c.presets(method)["Standard analysis v0.4"]
        t = e[f"{method}_time"]
        s, r = int(((t >= a) & (t < b + 1)).sum()), int(((t >= x) & (t < y + 1)).sum())
        assert metric(app, "Signal / background") == f"{s:,} / {r:,}"
        openings = d.runs.loc[d.runs["series"] == 9107, "openings"].sum()
        expected = -openings * np.log(1 - (s - r) / openings)
        assert float(metric(app, "Poisson").split(" ")[0].replace(",", "")) == pytest.approx(
            expected, abs=0.051)


def test_windows_move_with_their_unit(app):
    go(app, "protons")
    before = metric(app, "Signal / background")
    assert widget(app, "number_input", "Signal from").value == pytest.approx(33.0)
    choose(app, "selectbox", "Time axis", "sample")
    assert widget(app, "number_input", "Signal from").value == 586
    assert metric(app, "Signal / background") == before
    choose(app, "number_input", "Signal from", 640.0)
    assert metric(app, "Signal / background") != before
    assert widget(app, "selectbox", "Preset").value == "My own windows"
    choose(app, "selectbox", "Time axis", "us")
    assert widget(app, "number_input", "Signal from").value == pytest.approx(38.4)
    choose(app, "selectbox", "Preset", "Standard analysis v0.4")
    assert metric(app, "Signal / background") == before
    choose(app, "radio", "Energy and time from", "trap")
    assert widget(app, "number_input", "Signal from").value == pytest.approx(19.0)
    choose(app, "selectbox", "Preset", c.DOOR_PRESET)
    assert widget(app, "number_input", "Signal from").value == pytest.approx(17.0)
    choose(app, "radio", "Energy and time from", "spec")
    assert widget(app, "number_input", "Signal from").value == pytest.approx(33.0)


def test_overlapping_windows_give_a_message(app):
    go(app, "protons")
    choose(app, "number_input", "Background from", 40.0)
    assert any("overlap" in e.value for e in app.error)
    go(app, "lifetime")
    assert any("overlap" in e.value for e in app.error)
    go(app, "protons")
    choose(app, "selectbox", "Preset", "Standard analysis v0.4")
    assert not app.error


def test_cut_and_bands(app):
    go(app, "protons")
    timing, direct = metric(app, "Poisson"), metric(app, "Direct")
    choose(app, "radio", "Apply the cut to", "energy")
    choose(app, "number_input", "Low (keV)", 15.0)
    assert metric(app, "Poisson") == timing
    assert metric(app, "Direct") != direct
    choose(app, "radio", "Apply the cut to", "both")
    assert metric(app, "Poisson") != timing
    choose(app, "radio", "Apply the cut to", "off")
    assert (metric(app, "Poisson"), metric(app, "Direct")) == (timing, direct)
    choose(app, "radio", "Place the band edges", "fixed")
    edges = widget(app, "text_input", "Edges").value
    assert [float(v) for v in edges.split(",")] == pytest.approx([10, 30, 50, 70, 90], abs=0.01)
    choose(app, "text_input", "Edges", "10, 25")
    assert metric(app, "Direct") != direct
    choose(app, "text_input", "Edges", "30, 10")
    assert any("rising" in e.value for e in app.error)
    choose(app, "text_input", "Edges", "10, 30, 50")
    assert not app.error
    choose(app, "radio", "Place the band edges", "series")
    assert metric(app, "Direct") == direct


def test_bands_of_2023_and_deposits(app):
    go(app, "protons")
    direct = float(metric(app, "Direct").split(" ")[0].replace(",", ""))
    choose(app, "radio", "Place the band edges", "width")
    other = float(metric(app, "Direct").split(" ")[0].replace(",", ""))
    assert other != direct
    assert other == pytest.approx(direct, rel=0.04)
    go(app, "lifetime")
    before = float(metric(app, "Neutron lifetime").split(" ")[0])
    choose(app, "selectbox", "Deposit", "30-H5")
    assert widget(app, "number_input", "Areal density").value == pytest.approx(28.55)
    after = float(metric(app, "Neutron lifetime").split(" ")[0])
    assert after == pytest.approx(before * 39.30 / 28.55, abs=0.2)
    choose(app, "selectbox", "Deposit", "40-H6")
    assert float(metric(app, "Neutron lifetime").split(" ")[0]) == before


def seconds(at):
    return float(metric(at, "Neutron lifetime").split(" ")[0])


def test_trap_lengths(app):
    go(app, "lifetime")
    measured = seconds(app)
    go(app, "series")
    choose(app, "radio", "Length of the central trap", "average")
    go(app, "lifetime")
    average = seconds(app)
    assert average != measured
    assert average == pytest.approx(measured, rel=0.004)
    go(app, "series")
    choose(app, "number_input", "Electrode length", 20.76)  # 10 % more with the spacer
    go(app, "lifetime")
    assert seconds(app) == pytest.approx(1.1 * average, abs=0.2)
    go(app, "series")
    choose(app, "radio", "Trap", "Mark III")
    assert widget(app, "number_input", "Electrode length").value == pytest.approx(26.6)
    assert widget(app, "number_input", "Spacer length").value == pytest.approx(4.8)
    assert widget(app, "number_input", "Electrodes in the door").value == 2
    go(app, "lifetime")
    assert seconds(app) == pytest.approx(average * 31.4 / 21.6, abs=0.3)
    go(app, "series")
    choose(app, "radio", "Trap", "Mark II")
    go(app, "lifetime")
    assert seconds(app) == measured
    info = app.session_state["series"].copy()
    info["length_cm"] = 2 * np.array([6.5, 8.65, 10.8, 12.95, 15.1, 17.3, 19.45])
    app.session_state["series"] = info
    fail_on_error(app.run())
    assert seconds(app) == pytest.approx(2 * measured, rel=0.01)


def test_nonlinearity_factor(app):
    from bl2proton.trap import NONLINEARITY

    before = app.session_state["series"].copy()
    go(app, "tables")
    choose(app, "radio", "Table", "series")
    plain = app.dataframe[0].value
    go(app, "series")
    choose(app, "toggle", "nonlinearity", True)
    go(app, "tables")
    corrected = app.dataframe[0].value
    for i, n in enumerate(before["electrodes"]):
        assert corrected["spec_poisson_ratio"][i] / plain["spec_poisson_ratio"][i] == (
            pytest.approx(NONLINEARITY["Mark II"][int(n)][0]))


def test_corrections(app):
    go(app, "lifetime")
    assert metric(app, "Corrected lifetime").split(" ")[0] == str(seconds(app))
    table = app.session_state["store"]["corrections"].copy()
    table.loc[0, ["seconds", "sd"]] = [5.2, 0.8]
    table.loc[2, ["seconds", "sd"]] = [-1.0, 1.0]
    app.session_state["store"]["corrections"] = table
    go(app, "overview")
    go(app, "lifetime")
    assert float(metric(app, "Corrected lifetime").split(" ")[0]) == pytest.approx(
        seconds(app) + 4.2, abs=0.11)


def test_every_opening_files_start_with_a_cut(tmp_path):
    from bl2proton.synthetic import Truth, write_run

    for series, n in ((9301, 3), (9302, 9)):
        write_run(tmp_path, np.random.default_rng(n), series, 1, n, 6000, Truth(), stream=5)
    (tmp_path / "series.csv").write_text("series,electrodes,trap_ms\n9301,3,20\n9302,9,20\n")
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(at.run())
    go(at, "files")
    choose(at, "text_input", "Folder with", str(tmp_path))
    choose(at, "toggle", "Save the analysis", False)
    choose(at, "number_input", "Proton files", 5)
    press(at, "Read the files")
    go(at, "protons")
    assert widget(at, "radio", "Apply the cut to").value == "both"
    good = metric(at, "Poisson corrected")
    direct = metric(at, "Direct")
    assert float(good.split(" ")[0]) == pytest.approx(float(direct.split(" ")[0]), rel=0.1)
    choose(at, "radio", "Apply the cut to", "off")
    assert any("empty ones" in w.value for w in at.warning)
    assert metric(at, "Poisson corrected") != good


def test_switching_a_run_off_changes_everything(app):
    go(app, "monitor")
    monitor = metric(app, "Alphas + tritons")
    go(app, "lifetime")
    life = metric(app, "Neutron lifetime")
    d = app.session_state["data"]
    runs = d.runs.loc[d.runs["series"] == 9107, "run"].iloc[:20]
    app.session_state["runs_off"] = {(9107, int(run)) for run in runs}
    fail_on_error(app.run())
    assert metric(app, "Neutron lifetime") != life
    go(app, "monitor")
    assert metric(app, "Alphas + tritons") != monitor
    assert any("20 run(s) switched off" in x.value for x in app.caption)


def test_missing_monitor_file_leaves_the_run_out(app):
    d = app.session_state["data"]
    run = int(d.runs.loc[d.runs["series"] == 9107, "run"].iloc[0])
    d.monitor = d.monitor[~((d.monitor["series"] == 9107) & (d.monitor["run"] == run))]
    app.session_state["cache"] = {}
    go(app, "lifetime")
    assert any("no neutron file" in w.value for w in app.warning)
    assert metric(app, "Neutron lifetime")


def test_settings_change_and_new_extraction(raw_app):
    go(raw_app, "protons")
    old = raw_app.session_state["data"].events["spec_energy"].to_numpy().copy()
    go(raw_app, "extraction")
    widget(raw_app, "number_input", "Samples left out").set_value(150)
    press(raw_app, "Use these settings")
    assert any("have changed" in w.value for w in raw_app.warning)
    assert (raw_app.session_state["data"].events["spec_energy"] == old).all()
    press(raw_app, "Extract again")
    assert not any("have changed" in w.value for w in raw_app.warning)
    assert not (raw_app.session_state["data"].events["spec_energy"] == old).all()
    press(raw_app, "Back to the standard")
    press(raw_app, "Extract again")
    assert (raw_app.session_state["data"].events["spec_energy"] == old).all()


def test_scan_of_the_filter(raw_app):
    go(raw_app, "extraction")
    choose(raw_app, "number_input", "Events to use", 600)
    press(raw_app, "Run the scan")
    assert len(plots(raw_app)) == 2
    text = next(b.label for b in raw_app.button if b.label.startswith("Use rise"))
    press(raw_app, "Use rise")
    rise, top = (int(v) for v in re.findall(r"\d+", text))
    trap = raw_app.session_state["settings"].trap
    assert (trap.energy_rise, trap.energy_top) == (rise, top)


def test_calibration_changes_the_axis_and_not_the_count(app):
    go(app, "protons")
    count = metric(app, "Direct")
    go(app, "calibration")
    choose(app, "number_input", "Gain (keV/V)", 60.0)
    go(app, "spectra")
    choose(app, "radio", "View", "energy")
    marks = [t for t in app.caption if "Single-proton peak at" in t.value][0].value
    assert float(re.findall(r"at ([\d.]+) keV", marks)[0]) == pytest.approx(24.0, abs=0.4)
    go(app, "protons")
    assert metric(app, "Direct") == count
    go(app, "calibration")
    press(app, "keV/V for the energy axis")
    assert widget(app, "number_input", "Gain (keV/V)").value == pytest.approx(50.38, abs=0.1)


def test_long_example_and_its_waveform_files_agree(app, raw_app):
    long, raw = app.session_state["data"].events, raw_app.session_state["data"].events
    both = raw.merge(long, on=["series", "run", "row"], suffixes=("", "_long"))
    assert len(both) == len(raw) > 4000
    for m in METHODS:
        for what in ("energy", "time"):
            np.testing.assert_allclose(both[f"{m}_{what}"], both[f"{m}_{what}_long"], rtol=1e-5)


def test_new_settings_without_waveform_files(app):
    go(app, "extraction")
    widget(app, "number_input", "Samples left out").set_value(150)
    press(app, "Use these settings")
    assert any("cannot be extracted again" in i.value for i in app.info)
    assert not any("Extract again" in b.label for b in app.button)


def test_waveform_browser(app):
    go(app, "waveforms")
    for method in METHODS:
        choose(app, "radio", "Energy and time from", method)
        for kind in ("1", "2", "background", "rail", "missing", "all"):
            choose(app, "selectbox", "Show", kind)
    first = plots(app)[0]["data"][0]["y"]
    press(app, "Next")
    assert widget(app, "number_input", "Event").value == 2
    assert plots(app)[0]["data"][0]["y"] != first
    press(app, "Previous")
    assert plots(app)[0]["data"][0]["y"] == first


def test_waveform_page_shows_the_extracted_numbers(app):
    go(app, "waveforms")
    choose(app, "selectbox", "Energy axis", "au")
    e = app.session_state["data"].events
    e = e[e["series"] == 9107].iloc[0]
    shown = app.dataframe[0].value
    for row, m in zip(shown.itertuples(index=False), METHODS, strict=True):
        assert row[2] == pytest.approx(e[f"{m}_energy"], abs=0.06)


def test_systematic_test_tab(app):
    go(app, "lifetime")
    choose(app, "radio", "Horizontal axis", "trap_ms")
    info = app.session_state["series"].copy()
    info["setting"] = [600, 600, 800, 800, 800, 1000, 1000]
    app.session_state["series"] = info
    choose(app, "radio", "Horizontal axis", "setting")
    choose(app, "radio", "Vertical axis", "lifetime")
    assert "mirror voltage" in titles(app)[-1]


def test_monitor_page(app):
    go(app, "monitor")
    before = metric(app, "Alphas + tritons")
    choose(app, "number_input", "Background length", 0.0)
    assert metric(app, "Alphas + tritons") != before
    choose(app, "radio", "Show", "one")
    for view in VIEWS["monitor"]:
        choose(app, "radio", "View", view)
        assert plots(app)
        assert all("Series 9107" in t for t in titles(app))


def saved_folder(folder):
    return next(p for p in folder.iterdir() if p.is_dir())


def test_saved_analysis_opens_again(app, tmp_path):
    go(app, "series")
    choose(app, "radio", "Length of the central trap", "average")
    go(app, "lifetime")
    life = metric(app, "Neutron lifetime")
    go(app, "export")
    choose(app, "text_input", "Folder", str(tmp_path))
    choose(app, "multiselect", "Tables with every event", [])
    press(app, "Save the analysis")
    assert app.success
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(at.run())
    go(at, "files")
    choose(at, "text_input", "Folder of the saved analysis", str(saved_folder(tmp_path)))
    fail_on_error(next(b for b in at.button if b.label == "Open").click().run())
    go(at, "lifetime")
    assert metric(at, "Neutron lifetime") == life


@pytest.mark.parametrize(("page", "view"), [(p, v) for p, vs in VIEWS.items() for v in vs])
def test_every_view(app, page, view):
    go(app, page)
    choose(app, "radio", "View", view)
    assert plots(app)
    for method in ("trap", "gauss"):
        choose(app, "radio", "Energy and time from", method)
    choose(app, "selectbox", "Series on screen", 9101)
    choose(app, "selectbox", "Energy axis", "au")
    choose(app, "selectbox", "Time axis", "sample")
    assert plots(app)
    assert not app.error


@pytest.mark.parametrize("methods", [("spec",), ("trap",), ("spec", "gauss"), ("gauss", "trap")])
def test_chosen_methods_only(methods):
    at = open_files(methods=methods)
    assert at.session_state["data"].methods == methods
    for page in PAGES:
        go(at, page)
        assert not at.error, page
        found = widget(at, "radio", "Energy and time from")
        assert found.options == [METHOD_NAMES[m] for m in methods]
        for view in VIEWS.get(page, []):
            choose(at, "radio", "View", view)
            assert not at.error, view
    go(at, "lifetime")
    assert seconds(at) > 0
    go(at, "files")
    press(at, "Add")
    assert at.session_state["data"].methods == METHODS
    full = open_files().session_state["data"].events
    now = at.session_state["data"].events
    for m in METHODS:
        np.testing.assert_allclose(now[f"{m}_energy"], full[f"{m}_energy"], rtol=1e-12)


@pytest.mark.parametrize("what", ["proton", "neutron"])
def test_one_kind_of_file(what):
    at = open_files(what=what)
    d = at.session_state["data"]
    assert (len(d.events) == 0) == (what == "neutron")
    assert (len(d.monitor) == 0) == (what == "proton")
    for page in PAGES:
        go(at, page)
        assert not at.error, page
        for view in VIEWS.get(page, []):
            if any(w.label == "View" for w in at.radio):
                choose(at, "radio", "View", view)
                assert not at.error, view
    go(at, "monitor" if what == "neutron" else "protons")
    if what == "neutron":
        choose(at, "radio", "View", "ratio")
    assert plots(at)
    go(at, "export")
    if what == "neutron":
        press(at, "Prepare the plots")
        assert not at.warning


def test_choice_of_runs(tmp_path):
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(at.run())
    go(at, "files")
    assert metric(at, "Proton files") == metric(at, "Neutron files") == "14"
    choose(at, "multiselect", "Series", [9102, 9105, 9107])
    assert metric(at, "Proton files") == metric(at, "Neutron files") == "6"
    choose(at, "number_input", "At most", 1)
    assert metric(at, "Proton files") == metric(at, "Neutron files") == "3"
    choose(at, "text_input", "Runs", "9999")
    assert metric(at, "Proton files") == "0"
    assert next(b for b in at.button if b.label == "Read the files").disabled
    choose(at, "text_input", "Runs", "5 to 9")
    assert any("not a run number" in e.value for e in at.error)
    choose(at, "text_input", "Runs", "")
    found = [w for w in at.text_input if w.label == "Folder"][0]
    fail_on_error(found.set_value(str(tmp_path)).run())
    press(at, "Read the files")
    d = at.session_state["data"]
    assert len(d.runs) == 3 == d.monitor.groupby(["series", "run"]).ngroups
    made = saved_folder(tmp_path)
    names = {p.name for p in made.iterdir()}
    assert {"series_summary.csv", "events_9102.csv", "events", "runs.csv", "monitor.csv",
            "choices.json", "settings.yaml"} <= names
    table = pd.read_csv(made / "events_9102.csv")
    assert len(table) == (d.events["series"] == 9102).sum()
    assert {"series", "run", "row", "proton_file", "gauss_energy_sd", "trap_time_us",
            "spec_window"} <= set(table)


def test_summary_follows_the_series_table(tmp_path):
    at = open_files(save=tmp_path)
    summary = saved_folder(tmp_path) / "series_summary.csv"
    before = pd.read_csv(summary)
    info = at.session_state["series"].copy()
    info["trap_ms"] = 10.0
    at.session_state["series"] = info
    go(at, "series")
    after = pd.read_csv(summary)
    assert (after["trapping_time_ms"] == 10).all()
    assert not np.allclose(after["spec_poisson_ratio"], before["spec_poisson_ratio"])


def test_unmatched_files_are_left_out(tmp_path):
    from bl2proton.synthetic import Truth, write_run

    rng = np.random.default_rng(3)
    for run in (1, 2, 3):
        write_run(tmp_path, rng, 9401, run, 5, 3000, Truth())
    (tmp_path / "s_9401_r_000002_6.dat").unlink()
    (tmp_path / "s_9401_r_000003_1.dat").unlink()
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(at.run())
    go(at, "files")
    choose(at, "text_input", "Folder with", str(tmp_path))
    assert metric(at, "Proton files") == metric(at, "Neutron files") == "1"
    choose(at, "radio", "Read", "proton")
    assert metric(at, "Proton files") == "2"
    choose(at, "radio", "Read", "neutron")
    assert metric(at, "Neutron files") == "2"


def test_other_file_types(tmp_path):
    for path in (ROOT / "example_data" / "files" / "9101").glob("*.dat"):
        name = path.name.replace("_1.dat", "_2.dat").replace("_6.dat", "_8.dat")
        (tmp_path / name).write_bytes(path.read_bytes())
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(at.run())
    go(at, "files")
    choose(at, "text_input", "Folder with", str(tmp_path))
    choose(at, "toggle", "Save the analysis", False)
    choose(at, "number_input", "Proton files", 2)
    choose(at, "number_input", "Neutron files", 8)
    press(at, "Read the files")
    d = at.session_state["data"]
    assert len(d.runs) == 2 and len(d.monitor) == 8 and len(d.events) > 300
    for page in PAGES:
        go(at, page)
        assert not at.error, page


def test_tables(app):
    go(app, "tables")
    for kind in ("events", "runs", "neutrons", "series", "lifetime"):
        choose(app, "radio", "Table", kind)
        for how in ("csv", "txt", "itx"):
            choose(app, "radio", "File type", how)
            press(app, "Make the file")
            content = app.session_state["table_file"][1]
            assert len(content) > 100
            assert content.startswith(b"IGOR") == (how == "itx")
    choose(app, "radio", "Table", "runs")
    table = app.dataframe[0].value
    go(app, "protons")
    assert float(metric(app, "Net trap").split(" ")[0].replace(",", "")) == pytest.approx(
        table["spec_net"].sum(), abs=0.06)


def test_table_conditions(app):
    go(app, "tables")
    app.selectbox(key="rule:events:0:c").set_value("spec_window")
    app.text_input(key="rule:events:0:v").set_value("signal")
    fail_on_error(app.run())
    count = next(int(x.value.split(" ")[0].replace(",", "")) for x in app.caption
                 if " rows and " in x.value)
    e = app.session_state["data"].events
    t = e.loc[e["series"] == 9107, "spec_time"]
    assert count == ((t >= 586) & (t < 906)).sum()


def test_editor_changes_reach_the_pages(app):
    go(app, "editor")
    choose(app, "selectbox", "Plot", "timing_spectrum")
    choose(app, "text_input", "Title", "Protons of June")
    choose(app, "text_input", "Name of the axis", "My time")
    choose(app, "toggle", "Logarithmic", True)
    choose(app, "number_input", "From", 5.0)
    choose(app, "number_input", "To", 80.0)
    axis = plots(app)[0]["layout"]["xaxis"]
    assert axis["title"]["text"] == "My time" and axis["type"] == "log"
    assert axis["range"] == pytest.approx([np.log10(5), np.log10(80)])
    choose(app, "color_picker", "Color", "#00aa00")
    choose(app, "number_input", "Line width", 3.0)
    assert plots(app)[0]["data"][0]["line"] == {"color": "#00aa00", "width": 3.0}
    press(app, "Area")
    choose(app, "number_input", "Left", 20.0)
    press(app, "Text")
    choose(app, "text_area", "Text", "Look here")
    figure = plots(app)[0]["layout"]
    assert "Protons of June" in figure["title"]["text"]
    assert any(shape["x0"] == 20.0 for shape in figure["shapes"])
    assert any(a["text"] == "Look here" for a in figure["annotations"])
    go(app, "spectra")
    choose(app, "radio", "View", "time")
    assert "Protons of June" in titles(app)[0]
    go(app, "editor")
    choose(app, "toggle", "Use the changes", False)
    go(app, "spectra")
    assert "Protons of June" not in titles(app)[0]
    go(app, "editor")
    press(app, "Undo all changes")
    assert "Protons of June" not in titles(app)[0]


def test_editor_opens_every_plot(app):
    go(app, "editor")
    names = widget(app, "selectbox", "Plot").options
    assert len(names) >= 28
    import sys

    sys.path.insert(0, str(ROOT / "dashboard"))
    import plots as p

    for name in p.PLOTS:
        choose(app, "selectbox", "Plot", name)
        assert not app.error, name
        if name == "systematic_test":
            continue
        assert plots(app), name
        choose(app, "selectbox", "Where the plot", "One journal column")
        assert plots(app)[0]["layout"]["width"] == 560


def test_run_list_of_one_series(app):
    go(app, "series")
    st_off = app.session_state["runs_off"] if "runs_off" in app.session_state else set()
    assert not st_off
    assert set(app.session_state["run_base"]["series"]) == {9107}
    app.session_state["runs_off"] = {(9107, 8)}
    choose(app, "selectbox", "Series on screen", 9101)
    assert set(app.session_state["run_base"]["series"]) == {9101}
    assert app.session_state["runs_off"] == {(9107, 8)}


def test_own_plots(app):
    go(app, "editor")
    choose(app, "radio", "Plot", "own")
    for table in ("Events", "Runs", "Neutron counts", "Summary", "Every method", "Lifetimes"):
        key = {"Events": "events", "Runs": "runs", "Neutron counts": "neutrons",
               "Summary": "summary", "Every method": "series", "Lifetimes": "lifetime"}[table]
        choose(app, "selectbox", "Table", key)
        for kind in ("Histogram", "Points", "Line", "2-D histogram", "3-D surface"):
            choose(app, "selectbox", "Kind of plot", kind)
            assert plots(app), (table, kind, [e.value for e in app.error])
    choose(app, "selectbox", "Table", "runs")
    choose(app, "selectbox", "Kind of plot", "Points")
    choose(app, "selectbox", "Curve fit", "Line")
    assert any("Curve fit" in a["text"] for a in plots(app)[0]["layout"]["annotations"])
    press(app, "Add a layer")
    choose(app, "text_input", "Title", "Two layers")
    assert "Two layers" in titles(app)[0]


def test_figures_and_tables_archive(app):
    import io
    import zipfile

    go(app, "export")
    choose(app, "selectbox", "Dots per inch", 150)
    press(app, "Prepare the plots")
    assert not app.warning
    with zipfile.ZipFile(io.BytesIO(app.session_state["archive"][0])) as archive:
        names = archive.namelist()
    assert sum(n.startswith("plots/") for n in names) >= 24
    assert {"tables/runs_9101.csv", "tables/neutrons_9107.csv", "tables/summary.csv",
            "tables/selection.txt"} <= set(names)
