import numpy as np
import pytest
from scipy.optimize import curve_fit

from bl2proton.extraction import (
    extract,
    gaussian,
    gaussian_fit,
    response,
    spec_maximum,
    trapezoid,
    trapezoid_measure,
)
from bl2proton.settings import GaussSettings, Settings, SpecSettings, TrapSettings
from bl2proton.synthetic import Truth, make_waveforms

N = np.arange(2048.0)


def pulses(places, rng_seed=3):
    rng = np.random.default_rng(rng_seed)
    return make_waveforms(rng, [[p] if isinstance(p, tuple) else p for p in places], Truth())


def test_spec_maximum_against_a_plain_loop():
    spec, _ = pulses([(300, 1.0), (600, 1.1), (1900, 0.9), (20, 1.0), [(500, 1.0), (540, 1.0)]])
    s = SpecSettings()
    found = spec_maximum(spec, s)
    for i, y in enumerate(spec.astype(float)):
        peak = int(np.argmax(y))
        baseline = np.mean([v for n, v in enumerate(y) if abs(n - peak) >= s.exclusion])
        assert found["time"][i] == peak
        assert found["baseline"][i] == pytest.approx(baseline)
        assert found["energy"][i] == pytest.approx(y[peak] - baseline)


def test_no_exclusion_uses_the_whole_average():
    y = np.zeros((1, 2048))
    y[0, 700] = 2048
    assert spec_maximum(y, SpecSettings(exclusion=0))["energy"][0] == pytest.approx(2047)


@pytest.mark.parametrize("fit_range", ["whole", "peak"])
def test_gaussian_fit_against_scipy(fit_range):
    spec, _ = pulses([(480 + 7 * i, 0.9 + 0.01 * i) for i in range(20)] + [(1880, 1.0), (30, 1.0)])
    start = spec_maximum(spec, SpecSettings())
    g = GaussSettings(fit_range=fit_range)
    found = gaussian_fit(spec, start, g)
    assert found["ok"].all()
    for i, y in enumerate(spec.astype(float)):
        peak = int(start["time"][i])
        use = np.ones(2048, bool) if fit_range == "whole" else np.abs(N - peak) <= g.half_range
        p0 = [start["baseline"][i], start["energy"][i], peak, 90]
        best, cov = curve_fit(gaussian, N[use], y[use], p0=p0, xtol=1e-12, ftol=1e-12)
        sd = np.sqrt(np.diag(cov))
        for k, name in enumerate(("baseline", "energy", "time", "width")):
            assert found[name][i] == pytest.approx(abs(best[k]) * np.sign(best[k]) if k < 3
                                                   else abs(best[k]), abs=2e-3 * sd[k])
            assert found[f"{name}_sd"][i] == pytest.approx(sd[k], rel=1e-3)


def test_gaussian_recovers_an_exact_peak():
    y = gaussian(N, -28669.0, 4843.9, 642.48, 94.4)[None]
    found = gaussian_fit(y, spec_maximum(y, SpecSettings()), GaussSettings())
    assert found["energy"][0] == pytest.approx(4843.9, rel=1e-6)
    assert found["time"][0] == pytest.approx(642.48, abs=1e-4)
    assert found["width"][0] == pytest.approx(94.4, rel=1e-6)


def test_flat_waveform_is_reported_and_not_dropped():
    flat = np.full((2, 2048), -28700, dtype="<i2")
    result = extract(flat, flat, Settings())
    assert len(result["spec_energy"]) == 2
    assert np.isnan(result["gauss_energy"]).all()


@pytest.mark.parametrize("rise,top,decay", [(140, 80, 700.0), (60, 0, 700.0), (33, 7, 350.0)])
def test_trapezoid_against_the_recursion(rise, top, decay):
    v = np.random.default_rng(1).normal(0, 100, 900)
    p = s = 0.0
    slow = []
    at = lambda i: v[i] if i >= 0 else 0.0  # noqa: E731
    for i in range(len(v)):
        d = at(i) - at(i - rise) - at(i - rise - top) + at(i - 2 * rise - top)
        p += d
        s += p + decay * d
        slow.append(s / (decay * rise))
    np.testing.assert_allclose(trapezoid(v, rise, top, decay)[0], slow, atol=1e-9)
    h = response(rise, top, decay)
    np.testing.assert_allclose(np.convolve(v, h)[: len(v)], slow, atol=1e-9)
    assert h[-1] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("start", [420, 500.0, 900])
def test_trapezoid_energy_and_time_of_a_clean_step(start):
    v = np.where(N >= start, 5000 * np.exp(-(N - start) / 700), 0.0)[None] - 1234
    t = TrapSettings()
    found, _ = trapezoid_measure(v, t)
    assert found["time"][0] == start
    assert found["energy"][0] == pytest.approx(5000, rel=2e-3)
    assert found["rising"][0] == pytest.approx(1, abs=0.01)
    assert found["falling"][0] == pytest.approx(-1, abs=0.01)
    late, _ = trapezoid_measure(v, TrapSettings(time_reference="maximum"))
    assert late["time"][0] == start + t.time_rise - 1


def test_trapezoid_cut_by_the_end_is_marked():
    v = np.where(N >= 1900, 5000 * np.exp(-(N - 1900) / 700), 0.0)[None]
    found, _ = trapezoid_measure(v, TrapSettings())
    assert not found["ok"][0]
    assert np.isfinite(found["energy"][0])


def test_result_does_not_depend_on_the_batch():
    spec, preamp = pulses([(450 + 13 * i, 1.0) for i in range(12)])
    whole = extract(spec, preamp, Settings())
    for i in range(12):
        one = extract(spec[i : i + 1], preamp[i : i + 1], Settings())
        for key, value in whole.items():
            assert float(one[key][0]) == pytest.approx(float(value[i]), rel=1e-9, nan_ok=True)


def test_all_methods_agree_on_time_and_energy():
    places = [(480 + i, 1.0) for i in range(60)]
    r = extract(*pulses(places), Settings())
    true = np.array([p[0] for p in places])
    assert np.mean(r["trap_time"] - true) == pytest.approx(0, abs=3)
    assert np.mean(r["spec_time"] - true) == pytest.approx(135, abs=5)
    assert np.mean(r["gauss_time"] - true) == pytest.approx(149, abs=5)
    assert np.mean(r["spec_energy"]) == pytest.approx(6550, rel=0.02)
    assert np.mean(r["gauss_energy"]) == pytest.approx(6450, rel=0.02)
    assert np.mean(r["trap_energy"]) == pytest.approx(5400, rel=0.02)
