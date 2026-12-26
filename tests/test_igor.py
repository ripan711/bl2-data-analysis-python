"""The Python and the Igor Pro versions must give the same numbers."""

import numpy as np
import pytest

from bl2proton.calibration import kev_per_count
from bl2proton.counting import Gates, count_protons
from bl2proton.io import scan_folder
from bl2proton.lifetime import Deposit, Timing, neutron_lifetime, rate_ratio
from bl2proton.monitor import monitor_total, read_monitor
from bl2proton.process import extract_files
from bl2proton.settings import Settings

FACTOR = kev_per_count(4, 59.5 / 1.1819)
BANDS = tuple((a / FACTOR, b / FACTOR) for a, b in ((10, 30), (30, 50), (50, 70), (70, 90)))
# series: electrodes, signal, background, Poisson count, direct count, Poisson ratio
IGOR = {
    9001: (3, 120, 20, 100.503359, 111, 0.001036314013),
    9002: (5, 206, 20, 187.751553, 203, 0.001935950881),
    9003: (8, 306, 20, 288.064606, 312, 0.002970302608),
}


@pytest.fixture(scope="module")
def tables(igor_folder):
    files = scan_folder(igor_folder)
    events, runs = extract_files(files[files["type"] == 1], Settings())
    return events, runs, read_monitor(files)


def test_first_events(tables):
    events, _, _ = tables
    e = events[events["series"] == 9001].reset_index(drop=True)
    assert e.loc[0, "spec_time"] == 725
    assert e.loc[0, "spec_energy"] == pytest.approx(6445)
    assert e.loc[0, "spec_energy"] * FACTOR == pytest.approx(19.803375, abs=1e-6)
    assert e.loc[95, "spec_time"] == 739
    assert e.loc[95, "spec_energy"] * FACTOR == pytest.approx(79.606803, abs=1e-6)


def test_counts_ratios_and_lifetime(tables):
    events, runs, monitor = tables
    length, poisson, direct = [], [], []
    for series, (n, signal, background, p, d, ratio) in IGOR.items():
        r = runs[runs["series"] == series]
        total = count_protons(events[events["series"] == series], r, "spec",
                              Gates(bands=BANDS)).total
        assert (total["signal"], total["background"]) == (signal, background)
        assert total["poisson"] == pytest.approx(p, abs=1e-6)
        assert total["direct"] == pytest.approx(d, abs=1e-9)
        count, sd = monitor_total(monitor[monitor["series"] == series])
        assert count == 98_000
        seconds = Timing().exposure(10, total["openings"])
        a = rate_ratio(total["poisson"], total["poisson_sd"], count, sd, *seconds)
        b = rate_ratio(total["direct"], total["direct_sd"], count, sd, *seconds)
        assert a[0] == pytest.approx(ratio, abs=1e-12)
        length.append(n * 2.16)
        poisson.append(a)
        direct.append(b)
    for values, slope, chi2, seconds, sd in (
        (poisson, 0.0001807465, 0.439053, 811.537848, 93.201993),
        (direct, 0.0001934864, 0.321896, 758.103033, 91.173720),
    ):
        found = neutron_lifetime(length, *np.transpose(values), Deposit())
        assert found.line.slope == pytest.approx(slope, abs=1e-10)
        assert found.line.chi2 == pytest.approx(chi2, abs=1e-6)
        assert found.seconds == pytest.approx(seconds, abs=1e-5)
        assert found.sd == pytest.approx(sd, abs=1e-5)


def test_every_opening_file(igor_folder):
    files = scan_folder(igor_folder)
    events, runs = extract_files(files[files["type"] == 5], Settings())
    assert runs["openings"].tolist() == [256]
    total = count_protons(events, runs, "spec", Gates(bands=BANDS)).total
    assert (total["signal"], total["background"]) == (120, 20)
    assert total["poisson"] == pytest.approx(126.802288, abs=1e-6)
    assert total["direct"] == pytest.approx(111)


@pytest.mark.parametrize("method", ["gauss", "trap"])
def test_other_methods_find_the_same_protons(tables, method):
    from bl2proton.counting import presets

    events, runs, _ = tables
    windows = presets(method)["Standard analysis v0.4"]
    for series, (_, signal, background, p, _, _) in IGOR.items():
        total = count_protons(events[events["series"] == series], runs[runs["series"] == series],
                              method, Gates(*windows)).total
        assert (total["signal"], total["background"]) == (signal, background)
        assert total["poisson"] == pytest.approx(p, abs=1e-6)
