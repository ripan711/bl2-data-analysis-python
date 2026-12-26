import numpy as np
import pandas as pd
import pytest

from bl2proton import counting as c
from bl2proton import lifetime as lt
from bl2proton.calibration import fit_am241, gain_from_center, kev_per_count, read_histogram
from bl2proton.io import (
    DataError,
    clean_path,
    open_waveforms,
    read_counters,
    read_system_file,
    scan_folder,
)
from bl2proton.monitor import add_counts, monitor_total, read_monitor
from bl2proton.process import extract_files, load_analysis, save_analysis
from bl2proton.settings import METHODS, Settings
from bl2proton.synthetic import Truth, write_measurement
from bl2proton.trap import MARK_II, measured_length_cm
from bl2proton.units import EnergyUnit, TimeUnit


def table(times, energies, run=1):
    return pd.DataFrame({"run": run, "spec_time": np.array(times, float),
                         "spec_energy": np.array(energies, float)})


def one_run(openings=1000, run=1):
    return pd.DataFrame({"run": [run], "openings": [openings]})


def test_window_edges():
    e = table([585, 586, 905, 906, 1225, 1226], [10] * 6)
    half_open = c.count_protons(e, one_run(), "spec", c.Gates(include_stop=False)).total
    assert (half_open["signal"], half_open["background"]) == (2, 2)
    # The standard analysis counts both ends. Sample 906 is in both windows, so an event
    # there adds to both counts and to the error, and leaves the difference as it is.
    closed = c.count_protons(e, one_run(), "spec", c.Gates()).total
    assert (closed["signal"], closed["background"]) == (3, 3)
    assert (closed["scale"], closed["net"]) == (1, 0)
    assert closed["net_sd"] ** 2 == pytest.approx(6)


def test_shared_sample_in_the_direct_count():
    e = table([600, 906, 1000], [20, 20, 10])
    count = c.count_protons(e, one_run(), "spec", c.Gates(bands=((5, 15), (15, 25))))
    assert count.total["direct"] == 2 + (2 - 2) - 1
    assert count.total["direct_sd"] ** 2 == pytest.approx(4 + (4 + 4) + 1)
    assert count.bands["signal"].tolist() == [0, 2]
    assert count.bands["background"].tolist() == [1, 1]


def test_poisson_correction_and_error():
    value, sd = c.poisson(200, 15, 1000)
    assert value == pytest.approx(-1000 * np.log(0.8))
    assert sd == pytest.approx(15 / 0.8)
    assert np.isnan(c.poisson(1000, 1, 1000)[0])
    assert np.isnan(c.poisson(-1, 1, 1000)[0])


def test_direct_count_with_background():
    bands = ((5, 15), (15, 25))
    e = table([600, 600, 600, 1000, 1000], [10, 20, 20, 10, 40])
    total = c.count_protons(e, one_run(), "spec", c.Gates(bands=bands)).total
    assert total["direct"] == 1 + 2 + 2 - 1
    assert total["direct_sd"] == pytest.approx(np.sqrt(1 + 4 + 4 + 1))
    assert (total["signal"], total["background"]) == (3, 2)


def test_energy_cut_modes():
    bands = ((0, 100),)
    e = table([600, 600, 1000], [10, 50, 10])
    both = c.count_protons(e, one_run(), "spec", c.Gates(cut=(20, 90), bands=bands)).total
    assert (both["signal"], both["background"], both["direct"]) == (1, 0, 1)
    only = c.count_protons(
        e, one_run(), "spec", c.Gates(cut=(20, 90), cut_timing=False, bands=bands)).total
    assert (only["signal"], only["background"], only["direct"]) == (2, 1, 1)


def test_unequal_windows():
    e = table([600] * 10 + [1000] * 4, [10] * 14)
    g = c.Gates((586, 906), (906, 1546))
    total = c.count_protons(e, one_run(), "spec", g).total
    scale = 321 / 641  # samples in the signal window over samples in the background window
    assert total["scale"] == pytest.approx(scale)
    assert total["net"] == pytest.approx(10 - 4 * scale)
    assert total["net_sd"] == pytest.approx(np.sqrt(10 + 4 * scale**2))


def test_empty_run_still_counts_as_exposure():
    e = table([600] * 5, [10] * 5, run=1)
    runs = pd.DataFrame({"run": [1, 2], "openings": [100, 100]})
    found = c.count_protons(e, runs, "spec", c.Gates())
    assert found.total["openings"] == 200
    assert len(found.runs) == 2
    assert found.runs["signal"].tolist() == [5, 0]


@pytest.mark.parametrize("gates", [
    c.Gates((586, 1000), (906, 1226)), c.Gates((906, 586)), c.Gates(cut=(5, 2)),
    c.Gates(bands=((0, 10), (5, 20))), c.Gates((0, 3000), (3000, 4000)),
])
def test_bad_gates_are_refused(gates):
    with pytest.raises(ValueError):
        gates.check()


def test_missing_results_are_reported():
    e = table([600, np.nan], [10, np.nan])
    total = c.count_protons(e, one_run(), "spec", c.Gates()).total
    assert (total["events"], total["not_found"], total["signal"]) == (2, 1, 1)


def test_monitor_counts():
    t = add_counts(pd.DataFrame({"series": 1, "run": 1, "detector": [1, 2], "openings": 10,
                                 "c1": [110, 0], "c2": [100, 0], "c3": [52, 0], "c4": [4, 0]}))
    assert t.loc[0, ["pre_alpha", "alpha", "triton", "post_triton"]].tolist() == [10, 48, 48, 4]
    assert t.loc[0, "monitor"] == 92
    assert t.loc[0, "monitor_sd"] == pytest.approx(np.sqrt(100 + 4 * 4))
    assert t["review"].tolist() == [False, True]
    assert monitor_total(t.iloc[:1])[0] == 92


def test_lifetime_constant_and_known_line():
    value, sd = lt.Deposit().efficiency_velocity()
    assert value == pytest.approx(6.8174, rel=1e-3)
    assert sd / value == pytest.approx(0.00305, abs=2e-5)
    x = np.array([6.48, 10.8, 19.44])
    y = 1e-4 + x / (value * 880)
    found = lt.neutron_lifetime(x, y, 0.01 * y, lt.Deposit())
    assert found.seconds == pytest.approx(880)
    assert found.monitor_sd == pytest.approx(880 * sd / value)


def test_line_against_numpy():
    rng = np.random.default_rng(5)
    x, sd = np.linspace(1, 9, 9), rng.uniform(0.5, 2, 9)
    y = 3 + 2 * x + rng.normal(0, sd)
    line = lt.fit_line(x, y, sd)
    best, cov = np.polyfit(x, y, 1, w=1 / sd, cov="unscaled")
    assert [line.slope, line.intercept] == pytest.approx(best)
    assert [line.slope_sd**2, line.intercept_sd**2] == pytest.approx(np.diag(cov))
    assert line.covariance == pytest.approx(cov[0, 1])


def test_calibration():
    assert gain_from_center(1181.9) == pytest.approx(50.3765, abs=1e-4)
    assert kev_per_count(4, 50.3765) == pytest.approx(4 / 65536 * 50.3765)
    mv = np.arange(1000, 1400, 2.0)
    counts = np.random.default_rng(2).poisson(
        10 + 500 * np.exp(-0.5 * ((mv - 1181.9) / 20) ** 2))
    fit = fit_am241(mv, counts, 1100, 1260)
    assert abs(fit.center - 1181.9) < 4 * fit.center_sd
    text = "# mV, counts\n" + "\n".join(f"{a},{b}" for a, b in zip(mv, counts, strict=True))
    np.testing.assert_allclose(read_histogram(text)[1], counts)
    with pytest.raises(ValueError):
        fit_am241(mv, counts, 1000, 1004)


def test_units_go_back_and_forth():
    for kind in ("us", "bin", "sample"):
        unit = TimeUnit(kind)
        assert unit.sample(unit.show(586)) == 586
    assert TimeUnit("us").show(586) == pytest.approx(33.0)
    assert EnergyUnit("kev", 0.003).counts(30) == pytest.approx(10_000)


def test_settings_file():
    s = Settings().with_part("trap", energy_rise=160)
    assert Settings.from_yaml(s.to_yaml()) == s
    with pytest.raises(ValueError):
        Settings.from_yaml("trap: {speed: 3}")
    with pytest.raises(ValueError):
        Settings().with_part("trap", energy_rise=1200).check()


def test_damaged_files(tmp_path):
    (tmp_path / "s_0001_r_000001_1.dat").write_bytes(b"0" * 8209)
    (tmp_path / "s_0001_r_000001_6.dat").write_bytes(b"0" * 90)
    (tmp_path / "notes_1.dat").write_bytes(b"x")
    files = scan_folder(tmp_path)
    assert len(files) == 2
    assert (files["problem"] != "").all()
    with pytest.raises(DataError):
        open_waveforms(tmp_path / "s_0001_r_000001_1.dat")
    with pytest.raises(DataError):
        read_counters(tmp_path / "s_0001_r_000001_6.dat")
    assert clean_path(f"'{tmp_path}'") == tmp_path.resolve()
    with pytest.raises(ValueError):
        scan_folder(tmp_path / "missing")


def test_system_file(tmp_path):
    layout = np.dtype([("time", "<i4"), ("reading", "<f8", (10,))])
    data = np.zeros(3, layout)
    data["time"] = [1_600_000_000, 1_600_000_010, 1_600_000_020]
    data["reading"][:, 2] = [1, 2, 3]
    path = tmp_path / "s_0001_r_000001_4.dat"
    path.write_bytes(data.tobytes())
    found = read_system_file(path)
    assert found["reading_3"].tolist() == [1, 2, 3]
    assert str(found["time_utc"][0]) == "2020-09-13 12:26:40+00:00"


@pytest.fixture(scope="module")
def measurement(tmp_path_factory):
    folder = tmp_path_factory.mktemp("made")
    series = write_measurement(folder, (3, 6, 9), runs=3, openings=20_000, seed=11)
    files = scan_folder(folder)
    settings = Settings().with_part("digitizer", openings_per_run=20_000)
    events, runs = extract_files(files[files["type"] == 1], settings)
    return folder, series, files, events, runs, settings


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("how", ["poisson", "direct"])
def test_the_lifetime_put_in_comes_back(measurement, method, how):
    _, series, files, events, runs, _ = measurement
    monitor = read_monitor(files)
    truth = Truth()
    windows = c.presets(method)["Standard analysis v0.4"]
    length, ratio = [], []
    for row in series.itertuples():
        e, r = events[events["series"] == row.series], runs[runs["series"] == row.series]
        peak = c.single_peak(e, method, c.Gates(*windows))
        assert peak.fitted
        g = c.Gates(*windows, bands=c.bands_from_peak(peak.center))
        total = c.count_protons(e, r, method, g).total
        n, sd = monitor_total(monitor[monitor["series"] == row.series])
        length.append(measured_length_cm(MARK_II.table(), row.electrodes, 4))
        found = lt.rate_ratio(total[how], total[f"{how}_sd"], n, sd,
                              *lt.Timing().exposure(20, total["openings"]))
        expected = truth.slope * (length[-1] + truth.end_length_cm)
        assert abs(found[0] - expected) < 4 * found[1]
        ratio.append(found)
    life = lt.neutron_lifetime(length, *np.transpose(ratio), lt.Deposit())
    assert abs(life.seconds - truth.lifetime_s) < 4 * life.counting_sd


def test_save_and_open(measurement, tmp_path):
    _, series, files, events, runs, settings = measurement
    save_analysis(tmp_path, {"events": events, "runs": runs, "series": series,
                             "monitor": read_monitor(files)}, settings)
    tables, used = load_analysis(tmp_path)
    assert used == settings
    pd.testing.assert_frame_equal(tables["events"], events)
    with pytest.raises(ValueError):
        load_analysis(tmp_path / "nothing")


def test_every_opening_file_gives_the_same_protons(tmp_path):
    """With an energy cut, a _5 file must give the protons that were put in."""
    from bl2proton.synthetic import write_run

    made = write_run(tmp_path, np.random.default_rng(8), 9300, 1, 9, 10_000, Truth(), stream=5)
    files = scan_folder(tmp_path)
    events, runs = extract_files(files[files["type"] == 5], Settings())
    assert len(events) == 10_000
    expected = made["mean_per_opening"] * 10_000
    for method in METHODS:
        g = c.Gates(*c.presets(method)["Standard analysis v0.4"])
        peak = c.single_peak(events, method, g)
        assert peak.center == pytest.approx({"spec": 6560, "gauss": 6460, "trap": 5410}[method],
                                            rel=0.02)
        bands = c.bands_from_peak(peak.center)
        cut = c.Gates(g.signal, g.background, cut=(0.3 * peak.center, 1e5), bands=bands)
        total = c.count_protons(events, runs, method, cut).total
        for how in ("poisson", "direct"):
            assert abs(total[how] - expected) < 4 * np.sqrt(expected)


def test_bands_of_2023():
    bands = c.bands_from_width(21.0, 2.0 / np.sqrt(2))
    assert np.ravel(bands) == pytest.approx([13, 29, 29, 55, 55, 71, 71, 97])
    with pytest.raises(ValueError):
        c.bands_from_width(20.0, 5.0)


def test_two_streams_of_one_run_are_refused(measurement):
    _, _, files, *_ = measurement
    twice = pd.concat([files[files["type"] == 1]] * 2)
    with pytest.raises(ValueError):
        extract_files(twice, Settings())
