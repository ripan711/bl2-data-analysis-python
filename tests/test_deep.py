"""The deep count must agree with itself and with the ordinary count."""

import numpy as np
import pytest
from test_dashboard import ROOT, app, choose, go, metric  # noqa: F401

from bl2proton import deep
from bl2proton.counting import Gates, bands_from_peak, count_protons
from bl2proton.process import load_analysis


@pytest.fixture(scope="module")
def series():
    tables, _ = load_analysis(ROOT / "example_data" / "analysis")
    events, runs = tables["events"], tables["runs"]
    return (events[events["series"] == 9107].reset_index(drop=True), runs[runs["series"] == 9107])


@pytest.mark.parametrize("method", ["spec", "gauss", "trap"])
@pytest.mark.parametrize("change", [{}, {"cut": (4000.0, 9000.0)}, {"include_stop": False},
                                    {"cut": (4000.0, 9000.0), "cut_timing": False}])
def test_every_record_has_one_place(series, method, change):
    events, runs = series
    shift = 140 if method == "trap" else 0
    g = Gates((586 - shift, 906 - shift), (906 - shift, 1226 - shift),
              bands=bands_from_peak(events[f"{method}_energy"].median()), **change)
    count = count_protons(events, runs, method, g)
    table = deep.audit(count, g, 0.003).set_index("place")["records"]
    assert table.iloc[:-2].sum() == table["All records"] == len(events)
    shared = (count.marks["signal"] & count.marks["background"]).sum()
    assert table["Background window only"] == count.marks["background"].sum() - shared
    inside = table[[k for k in table.index if "ignal window" in k and "Before" not in k]].sum()
    assert inside == count.marks["signal"].sum()
    assert table["1 proton in the signal window"] == count.bands["signal"].iloc[0]


def test_difference_of_the_two_counts(series):
    events, runs = series
    g = Gates(bands=bands_from_peak(events["spec_energy"].median()))
    count = count_protons(events, runs, "spec", g)
    value, sd = deep.two_counts(count)
    assert value == pytest.approx(count.total["direct"] - count.total["poisson"])
    assert 0 < sd < count.total["poisson_sd"]


def test_two_equal_methods_agree(series):
    events, runs = series
    marks = count_protons(events, runs, "spec",
                          Gates(bands=bands_from_peak(events["spec_energy"].median()))).marks
    table, percent = deep.agreement(marks, marks)
    assert percent == 100 and table.sum() == marks["signal"].sum() == np.trace(table)


def test_page_follows_the_choices(app):  # noqa: F811
    go(app, "deep")
    first = metric(app, "Direct − Poisson"), metric(app, "Largest change")
    choose(app, "radio", "Energy and time from", "trap")
    assert (metric(app, "Direct − Poisson"), metric(app, "Largest change")) != first
    choose(app, "radio", "View", "outside")
    before = app.dataframe[-1].value["value"].iloc[0]
    choose(app, "number_input", "Early window from", -5.0)
    assert app.dataframe[-1].value["value"].iloc[0] != before
