"""Reading rules, trap lengths, tables, stability studies and the plot editor."""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from conftest import ROOT

from bl2proton import counting as c
from bl2proton import editor as E
from bl2proton import figures as F
from bl2proton import studies
from bl2proton import tables as T
from bl2proton import trap as tr
from bl2proton.io import (
    choose_numbers,
    pair_runs,
    read_counter_history,
    read_counters,
    scan_folder,
)
from bl2proton.lifetime import Deposit
from bl2proton.monitor import add_counts
from bl2proton.process import load_analysis, read_measurement
from bl2proton.settings import METHODS, Settings
from bl2proton.units import EnergyUnit

FILES = ROOT / "example_data" / "files"
WINDOWS = "Standard analysis v0.4"


@pytest.fixture(scope="module")
def example():
    tables, settings = load_analysis(ROOT / "example_data" / "analysis")
    return tables, settings


@pytest.fixture(scope="module")
def series(example):
    """Events, runs, gates and count of the longest trap."""
    events, runs = example[0]["events"], example[0]["runs"]
    e, r = events[events["series"] == 9107], runs[runs["series"] == 9107]
    windows = c.presets("spec")[WINDOWS]
    peak = c.single_peak(e, "spec", c.Gates(*windows))
    gates = c.Gates(*windows, bands=c.bands_from_peak(peak.center))
    return e, r, gates, peak, c.count_protons(e, r, "spec", gates)


# --- Files ------------------------------------------------------------------


@pytest.mark.parametrize(("text", "expected"), [
    ("", {1, 2, 3, 5, 8, 13}), ("1-3", {1, 2, 3}), ("2, 8", {2, 8}), ("1 - 2; 13", {1, 2, 13}),
    ("5–9 13", {5, 8, 13}), ("99", set()),
])
def test_run_text(text, expected):
    assert choose_numbers(text, [1, 2, 3, 5, 8, 13]) == expected


@pytest.mark.parametrize("text", ["a", "3-1", "1-", "1..5"])
def test_wrong_run_text(text):
    with pytest.raises(ValueError):
        choose_numbers(text, [1, 2, 3])


def test_pairs_need_both_files(tmp_path):
    for name in ("s_0001_r_000001_1.dat", "s_0001_r_000003_1.dat"):
        (tmp_path / name).write_bytes(bytes(8208))
    for name in ("s_0001_r_000001_6.dat", "s_0001_r_000002_6.dat"):
        (tmp_path / name).write_bytes(bytes(88))
    pairs = pair_runs(scan_folder(tmp_path))
    assert list(pairs["status"]) == ["both files", "no proton file", "no neutron file"]
    _, runs, monitor = read_measurement(scan_folder(tmp_path), Settings(), ("spec",))
    assert list(runs["run"]) == [1]
    assert monitor["run"].nunique() == 1
    with pytest.raises(ValueError, match="different types"):
        scan_folder(tmp_path, 1, 1)


def test_history_ends_at_the_final_count():
    path = next(FILES.rglob("*_6.dat"))
    final, openings = read_counters(path)
    history = read_counter_history(path, 40)
    assert history["opening"].iloc[-1] == openings
    for d in range(4):
        for k in range(4):
            assert history[f"d{d + 1}_c{k + 1}"].iloc[-1] == final[4 * d + k]


@pytest.mark.parametrize("methods", [("spec",), ("gauss",), ("trap",), ("spec", "trap")])
def test_only_the_chosen_methods(methods):
    files = scan_folder(FILES / "9101")
    full, _, _ = read_measurement(files, Settings())
    part, _, _ = read_measurement(files, Settings(), methods)
    assert {m for m in METHODS if f"{m}_energy" in part} == set(methods)
    for m in methods:
        np.testing.assert_array_equal(part[f"{m}_energy"], full[f"{m}_energy"])
        np.testing.assert_array_equal(part[f"{m}_time"], full[f"{m}_time"])


# --- Trap -------------------------------------------------------------------


def test_mark_ii_lengths():
    table = tr.MARK_II.table()
    # Electrodes 4 to 6 with their spacers, from Table I of Nico et al. (2005).
    assert tr.measured_length_cm(table, 3, 4) == pytest.approx(
        (18.591 + 18.759 + 18.573 + 3.014 + 2.997 + 3.002) / 10)
    assert tr.average_length_cm(3, 18.6, 3.0) == pytest.approx(6.48)
    assert tr.average_length_cm(5, 26.6, 4.8) == pytest.approx(15.7)
    with pytest.raises(ValueError):
        tr.measured_length_cm(table, 14, 4)
    assert (tr.MARK_II.largest, tr.MARK_III.largest) == (10, 8)
    for trap in tr.TRAPS.values():
        assert max(tr.NONLINEARITY[trap.name]) == trap.largest


# --- Tables -----------------------------------------------------------------


def read_itx(content: bytes) -> dict[str, list]:
    """A small reader for the parts of the Igor text format that I write."""
    waves, names, words = {}, [], False
    lines = content.decode("utf-8").split("\n")
    assert lines[0] == "IGOR"
    inside = False
    for line in lines[1:]:
        if line.startswith("WAVES"):
            words = line.startswith("WAVES/T")
            names = line.split("\t", 1)[1].split(", ")
            waves |= {n: [] for n in names}
        elif line == "BEGIN":
            inside = True
        elif line == "END":
            inside = False
        elif inside:
            parts = line.lstrip("\t").split("\t")
            assert len(parts) == len(names)
            for name, part in zip(names, parts, strict=True):
                waves[name].append(json.loads(part) if words else float(part))
        else:
            assert line == "" or line.startswith("X Note/K ")
    return waves


def test_event_table_and_igor_text(example, series):
    tables, settings = example
    e, r, gates, _, count = series
    table = T.event_table(e, r, settings, {("spec", 9107): gates}, {"spec": 0.003})
    assert len(table) == len(e)
    window = table["spec_window"]
    assert window.isin(["signal", "both"]).sum() == count.total["signal"]
    assert window.isin(["background", "both"]).sum() == count.total["background"]
    assert list(table)[:4] == ["series", "proton_file", "proton_file_mb", "events_in_file"]
    np.testing.assert_allclose(table["spec_energy_kev"], 0.003 * e["spec_energy"])
    np.testing.assert_allclose(table["spec_time_us"], 0.1 * (e["spec_time"] - 256))
    assert set(e) - {"series", "run", "row"} <= set(table)
    assert all(name in T.EVENT_COLUMNS for name in table)

    part = table.head(50)
    waves = read_itx(T.to_igor(part, "s9107_", T.EVENT_COLUMNS))
    assert len(waves) == part.shape[1]
    assert all(len(n) <= 31 and len(v) == 50 for n, v in waves.items())
    np.testing.assert_allclose(waves["s9107_spec_energy"], part["spec_energy"], rtol=1e-6)
    assert waves["s9107_spec_window"] == list(part["spec_window"])
    assert np.isnan(waves["s9107_opening"]).all()


def test_wave_names():
    assert T.wave_name("2 bad-name") == "w_2_bad_name"
    long = pd.DataFrame({"a" * 40: [1.0], "a" * 41: [2.0]})
    assert sorted(v[0] for v in read_itx(T.to_igor(long)).values()) == [1.0, 2.0]


def test_text_with_quotes_survives():
    table = pd.DataFrame({"note": ['a "b"', "c\\d", "e\tf"]})
    assert read_itx(T.to_igor(table))["note"] == ['a "b"', "c\\d", "e\tf"]


# --- Stability --------------------------------------------------------------


def test_window_scan_passes_through_the_value_in_use(series):
    e, r, gates, _, count = series
    table = studies.window_scan(e, r, "spec", gates, "end", [800, gates.signal[1], 1000])
    assert table["poisson"].iloc[1] == pytest.approx(count.total["poisson"])
    assert abs(table["poisson"].iloc[2] - table["poisson"].iloc[1]) < 60


def test_peaks_are_multiples(series):
    _, _, gates, peak, count = series
    table = studies.fit_peaks(count.marks, gates, peak.center, peak.sigma)
    assert table["center"].iloc[0] == pytest.approx(peak.center, rel=0.005)
    assert table["center"].iloc[1] / table["center"].iloc[0] == pytest.approx(2, abs=0.08)


def test_leaving_out_a_wrong_series_helps():
    length = np.arange(3, 10) * 2.16
    ratio = 1.65e-4 * (length + 1.8)
    ratio[3] *= 1.05
    table = studies.leave_one_out(list("abcdefg"), length, ratio, np.full(7, 1e-6), Deposit())
    assert table.loc[table["chi2"].idxmin(), "left_out"] == "d"


def test_three_neutron_counts_agree(example):
    table = studies.neutron_totals(add_counts(example[0]["monitor"]))
    assert list(table["detector"]) == [1, 2, 3, 4, "all"]
    for way in ("from_alphas", "from_tritons"):
        assert ((table[way] - table["from_both"]).abs() < 4 * table[f"{way}_sd"]).all()


# --- Plot editor ------------------------------------------------------------


def plain():
    fig = go.Figure(go.Scatter(x=[1, 2, 3], y=[1, 10, 100], name="Data", mode="lines"))
    fig.update_xaxes(title={"text": "x"}, range=[0, 4])
    fig.update_yaxes(title={"text": "y"}, type="log", range=[-1, 3])
    return F._finish(fig, "Title", "Second line")


def test_nothing_changes_without_a_recipe():
    fig = plain()
    same = E.apply(fig, {})
    assert same.layout.xaxis == fig.layout.xaxis
    assert same.layout.yaxis == fig.layout.yaxis
    assert E.title_parts(same) == ("Title", "Second line")
    assert same.data == fig.data


def test_recipe():
    recipe = {
        "looks": {"title": "New", "legend": "Top left"},
        "axes": {"x": {"title": "Time", "low": 1.0, "high": 2.5}, "y": {"log": False}},
        "curves": {"0": {"color": "#00aa00", "width": 4.0, "markers": True, "name": "Mine"}},
        "items": [
            {"kind": "area", "x0": 1.2, "x1": 1.8, "y0": 0, "y1": 1, "color": "#ffb000",
             "text": "Here"},
            {"kind": "line", "x0": 1, "x1": 2, "y0": 5, "y1": 5, "color": "#000000"},
            {"kind": "text", "x0": 2, "y0": 20, "text": "Note\nmore", "arrow": True},
        ],
        "size": {"width": 8.6, "height": 8.0, "letters": 0.5},
    }
    first = plain()
    fig = E.apply(first, E.from_json(E.to_json(recipe)))
    assert E.title_parts(fig)[0] == "New"
    assert tuple(fig.layout.xaxis.range) == (1.0, 2.5)
    assert fig.layout.yaxis.type == "linear"
    assert fig.layout.yaxis.range[0] == pytest.approx(0.1)
    assert fig.data[0].line.color == "#00aa00" and fig.data[0].mode == "lines+markers"
    assert len(fig.layout.shapes) == 2 and len(fig.layout.annotations) == 2
    assert fig.layout.width == round(8.6 / 2.54 * 96 / 0.5)
    assert E.title_parts(first)[0] == "Title"  # the original stays as it was


def test_text_on_a_logarithmic_axis():
    fig = E.apply(plain(), {"items": [{"kind": "text", "x0": 2, "y0": 100, "text": "a"}]})
    assert fig.layout.annotations[0].y == pytest.approx(2)
    with pytest.raises(ValueError):
        E.apply(plain(), {"items": [{"kind": "text", "x0": 2, "y0": -1, "text": "a"}]})
    with pytest.raises(ValueError):
        E.apply(plain(), {"axes": {"y": {"low": -1, "high": 5}}})


def test_image_has_the_size_in_centimeters(tmp_path):
    from PIL import Image

    size = {"width": 8.6, "height": 7.0, "letters": 0.6}
    fig = E.apply(plain(), {"size": size})
    path = tmp_path / "a.png"
    path.write_bytes(E.image(fig, "png", 300, size))
    image = Image.open(path)
    assert image.size[0] / 300 * 2.54 == pytest.approx(8.6, abs=0.03)
    assert image.info["dpi"][0] == pytest.approx(300, abs=0.1)


def test_wrong_design_file():
    with pytest.raises(ValueError):
        E.from_json('{"something": 1}')


def test_conditions():
    table = pd.DataFrame({"a": [1, 2, 3], "w": ["x", "y", "x"], "ok": [True, False, True]})
    assert len(E.keep_rows(table, [{"column": "a", "sign": "≥", "value": "2"}])) == 2
    assert len(E.keep_rows(table, [{"column": "w", "sign": "≠", "value": "x"}])) == 1
    assert len(E.keep_rows(table, [{"column": "ok", "sign": "=", "value": "true"}])) == 2
    with pytest.raises(ValueError):
        E.keep_rows(table, [{"column": "w", "sign": "<", "value": "x"}])


def test_own_fit_finds_the_numbers():
    rng = np.random.default_rng(1)
    table = pd.DataFrame({"e": rng.normal(20, 1.5, 50_000), "x": np.linspace(0, 10, 50_000)})
    table["y"] = 3 + 0.5 * table["x"]
    fig, _ = E.build([{"table": "t", "kind": "Histogram", "x": "e", "bins": 100, "low": 10,
                       "high": 30, "fit": "Gaussian"}], {"t": table}, {})
    peak = fig.data[-1].x[int(np.argmax(fig.data[-1].y))]
    assert peak == pytest.approx(20, abs=0.05)
    fig, remarks = E.build([{"table": "t", "kind": "Points", "x": "x", "y": "y", "fit": "Line"}],
                           {"t": table}, {})
    assert fig.data[-1].y[0] == pytest.approx(3, abs=0.01)
    assert remarks


@pytest.mark.parametrize("colors", F.COLOR_MAPS)
def test_map_adds_up(series, colors):
    from bl2proton.units import TimeUnit

    _, _, gates, peak, count = series
    fig = F.energy_time_map(count.marks, gates, TimeUnit.of("us", Settings().digitizer),
                            EnergyUnit("kev", 0.003), "spec", "", 0.5, 100, 8, peak,
                            colors=colors)
    heat = next(t for t in fig.data if t.type == "heatmap")
    counts = np.asarray(heat.customdata if heat.customdata is not None else heat.z, float)
    kev = 0.003 * count.marks["energy"]
    assert np.nansum(counts) == ((kev >= 0) & (kev < 100)).sum()
