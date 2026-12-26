"""Count protons from the extracted energies and times.

Two ways are used in chapter 6 of my dissertation. The first counts occupied
trap openings in the timing spectrum and corrects for multiple protons with
Poisson statistics. The second counts one, two, three and four protons
directly from the peaks of the energy spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from .extraction import gaussian
from .settings import GAUSS, SAMPLES, SPEC, TRAP

# The shaped spec amp pulse reaches its maximum about 14 us after the preamp
# step, so the trapezoid times need earlier windows than the other two methods.
SHAPING_DELAY = 140

PRESETS = {
    "Standard analysis v0.4": ((586, 906), (906, 1226)),
    "Selection from 2023": ((836, 1036), (1116, 1656)),
}
DOOR_PRESET = "20 µs after the door opens"


def presets(method: str) -> dict[str, tuple[tuple[int, int], tuple[int, int]]]:
    """Signal and background windows, in sample numbers, for one method."""
    if method in (SPEC, GAUSS):
        return dict(PRESETS)
    if method != TRAP:
        raise ValueError(f"Unknown method {method}")
    moved = {
        name: tuple((a - SHAPING_DELAY, b - SHAPING_DELAY) for a, b in windows)
        for name, windows in PRESETS.items()
    }
    # The door opens 22 us after the trigger, at sample 476. The signal runs
    # from 5 us before to 20 us after, the background over the next 25 us.
    moved[DOOR_PRESET] = ((426, 676), (676, 926))
    return moved


@dataclass(frozen=True)
class Gates:
    """Time windows in samples, energy cut and multiplicity bands in a.u."""

    signal: tuple[float, float] = (586, 906)
    background: tuple[float, float] = (906, 1226)
    include_stop: bool = True
    cut: tuple[float, float] | None = None
    cut_timing: bool = True
    bands: tuple[tuple[float, float], ...] = ()

    @property
    def scale(self) -> float:
        """Length of the signal window over the length of the background.

        The standard BL2 analysis counts the first and the last sample of both
        windows. When the windows touch, the sample between them is in both.
        """
        extra = 1 if self.include_stop else 0
        return (self.signal[1] - self.signal[0] + extra) / (
            self.background[1] - self.background[0] + extra
        )

    def check(self) -> None:
        for name, (low, high) in (("signal", self.signal), ("background", self.background)):
            if not 0 <= low < high <= SAMPLES:
                raise ValueError(f"The {name} window must lie inside the waveform.")
        if max(self.signal[0], self.background[0]) < min(self.signal[1], self.background[1]):
            raise ValueError("The signal and background windows overlap.")
        if self.cut and not self.cut[0] < self.cut[1]:
            raise ValueError("The lower energy cut must be below the upper one.")
        previous = -np.inf
        for low, high in self.bands:
            if not low < high:
                raise ValueError("Each proton band needs a lower edge below its upper edge.")
            if low < previous - 1e-9:
                raise ValueError("The proton bands overlap.")
            previous = high


def select(events: pd.DataFrame, method: str, gates: Gates) -> pd.DataFrame:
    """Mark each opening: inside the windows, inside the cut, and its band."""
    gates.check()
    energy = events[f"{method}_energy"].to_numpy(float)
    time = events[f"{method}_time"].to_numpy(float)
    found = np.isfinite(energy) & np.isfinite(time)
    stop = 1 if gates.include_stop else 0
    (s0, s1), (b0, b1) = gates.signal, gates.background
    in_signal = found & (time >= s0) & (time < s1 + stop)
    in_background = found & (time >= b0) & (time < b1 + stop)
    passed = found.copy()
    if gates.cut:
        passed &= (energy >= gates.cut[0]) & (energy < gates.cut[1])
    band = np.zeros(len(events), dtype=int)
    for number, (low, high) in enumerate(gates.bands, start=1):
        band[passed & (energy >= low) & (energy < high)] = number
    timing = passed if gates.cut_timing else found
    weight = in_signal.astype(float) - gates.scale * in_background
    return pd.DataFrame(
        {
            "run": events["run"].to_numpy(),
            "energy": energy,
            "time": time,
            "found": found,
            "signal": in_signal,
            "background": in_background,
            "passed": passed,
            "timing": timing,
            "band": band,
            "timing_weight": np.where(timing, weight, 0.0),
            "direct_weight": np.where(band > 0, band * weight, 0.0),
            "spread": in_signal + gates.scale**2 * in_background,
        },
        index=events.index,
    )


def poisson(net: float, net_sd: float, openings: float) -> tuple[float, float]:
    """Correct the number of occupied openings for multiple protons, Eq. 6.7."""
    occupied = net / openings if openings > 0 else np.nan
    if not 0 <= occupied < 1:
        return np.nan, np.nan
    return -openings * np.log1p(-occupied), net_sd / (1 - occupied)


def _totals(marks: pd.DataFrame, gates: Gates, openings: int) -> dict[str, float]:
    timing = marks["timing"]
    signal = int((marks["signal"] & timing).sum())
    background = int((marks["background"] & timing).sum())
    net = float(marks["timing_weight"].sum())
    net_sd = float(np.sqrt(marks["spread"][timing].sum()))
    corrected, corrected_sd = poisson(net, net_sd, openings)
    has_bands = bool(gates.bands)
    return {
        "events": len(marks),
        "not_found": int((~marks["found"]).sum()),
        "signal": signal,
        "background": background,
        "scale": gates.scale,
        "net": net,
        "net_sd": net_sd,
        "poisson": corrected,
        "poisson_sd": corrected_sd,
        "direct": float(marks["direct_weight"].sum()) if has_bands else np.nan,
        "direct_sd": (
            float(np.sqrt((marks["band"] ** 2 * marks["spread"]).sum())) if has_bands else np.nan
        ),
        "openings": openings,
        "per_opening": corrected / openings if openings else np.nan,
    }


@dataclass
class Count:
    """Proton count of one series with one extraction method."""

    total: dict[str, float]
    runs: pd.DataFrame
    bands: pd.DataFrame
    marks: pd.DataFrame


def count_protons(
    events: pd.DataFrame, runs: pd.DataFrame, method: str, gates: Gates
) -> Count:
    """Count the protons of one series. The run table supplies the openings.

    A run without any event above threshold still counts as an exposure. The
    Poisson correction of the series uses the summed counts, not the sum of
    the corrected runs.
    """
    marks = select(events, method, gates)
    total = _totals(marks, gates, int(runs["openings"].sum()))
    groups = dict(tuple(marks.groupby("run")))
    none = marks.iloc[:0]
    rows = [
        {"run": int(r.run), **_totals(groups.get(r.run, none), gates, int(r.openings))}
        for r in runs.sort_values("run").itertuples()
    ]
    bands = []
    for number, (low, high) in enumerate(gates.bands, start=1):
        chosen = marks[marks["band"] == number]
        signal, background = int(chosen["signal"].sum()), int(chosen["background"].sum())
        weight = chosen["signal"] - gates.scale * chosen["background"]
        bands.append(
            {
                "protons": number,
                "low": low,
                "high": high,
                "signal": signal,
                "background": background,
                "net": float(weight.sum()),
                "net_sd": float(np.sqrt(chosen["spread"].sum())),
                "counted": number * float(weight.sum()),
            }
        )
    return Count(total, pd.DataFrame(rows), pd.DataFrame(bands), marks)


@dataclass(frozen=True)
class Peak:
    """Single-proton peak of the energy spectrum, in a.u."""

    center: float
    center_sd: float
    sigma: float
    fitted: bool

    @property
    def fwhm(self) -> float:
        return 2 * np.sqrt(2 * np.log(2)) * self.sigma


def single_peak(events: pd.DataFrame, method: str, gates: Gates) -> Peak | None:
    """Find the single-proton peak in the background-subtracted spectrum.

    The fit covers 85 to 120 percent of the peak, because the low side has a
    tail from protons that lose energy in the dead layer.
    """
    marks = select(events, method, Gates(gates.signal, gates.background, gates.include_stop))
    inside = marks.loc[marks["signal"], "energy"].to_numpy()
    outside = marks.loc[marks["background"], "energy"].to_numpy()
    inside = inside[inside > 0]
    if len(inside) < 20:
        return None

    def net_counts(edges):
        raw, _ = np.histogram(inside, edges)
        under, _ = np.histogram(outside, edges)
        middle = (edges[1:] + edges[:-1]) / 2
        return middle, raw - gates.scale * under, raw + gates.scale**2 * under

    # Look for the bins that stand out most from the background. A _5 file holds
    # thousands of empty openings, so the tallest bin alone would be noise.
    x, net, variance = net_counts(np.linspace(0, np.percentile(inside, 99.5) * 1.02, 161))
    box = np.ones(5)
    strength = np.convolve(net, box, "same") / np.sqrt(np.convolve(variance, box, "same") + 1)
    top = float(x[int(np.argmax(strength))])
    if top <= 0 or strength.max() < 3:
        return None
    x, net, variance = net_counts(np.arange(0.5 * top, 1.6 * top, top / 40))
    top = float(x[int(np.argmax(np.convolve(net, box, "same")))])
    x, net, variance = net_counts(np.arange(0.5 * top, 1.6 * top, top / 40))
    near = inside[(inside > 0.8 * top) & (inside < 1.25 * top)]
    rough = Peak(float(np.median(near)), np.nan, float(np.std(near)), False)
    use = (x > 0.85 * top) & (x < 1.20 * top)
    sd = np.sqrt(np.maximum(variance, 1))
    try:
        best, cov = curve_fit(
            lambda e, a, c, w: gaussian(e, 0, a, c, w),
            x[use],
            net[use],
            p0=[max(net[use].max(), 1), top, 0.12 * top],
            sigma=sd[use],
            absolute_sigma=True,
            maxfev=4000,
        )
    except (RuntimeError, ValueError):
        return rough
    center, sigma = float(best[1]), abs(float(best[2])) / np.sqrt(2)
    error = float(np.sqrt(cov[1, 1]))
    sensible = abs(center / top - 1) < 0.15 and 0 < sigma < 0.4 * top and np.isfinite(error)
    return Peak(center, error, sigma, True) if sensible else rough


def bands_from_peak(center: float, lowest: float = 0.3, count: int = 4):
    """Put the band edges halfway between multiples of the single peak.

    The first band starts lower, just above the electronic noise, to keep the
    low energy tail of the single protons.
    """
    if center <= 0 or not 0 < lowest < 1.5:
        raise ValueError("The peak must be positive and the lowest edge between 0 and 1.5.")
    edges = [lowest * center] + [(k + 0.5) * center for k in range(1, count + 1)]
    return tuple((edges[i], edges[i + 1]) for i in range(count))


def bands_from_width(center: float, sigma: float):
    """The four bands of my 2023 Igor procedures.

    Singles lie within four widths of the peak, with the width w of the Igor
    Gaussian, which is sqrt(2) times sigma. Each of the next bands starts where
    the last one ends and is symmetric about 2, 3 and 4 times the peak.
    """
    w = np.sqrt(2) * sigma
    edges = [max(center - 4 * w, 0.0), center + 4 * w]
    for k in (2, 3, 4):
        edges.append(2 * k * center - edges[-1])
    if any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
        raise ValueError("The single-proton peak is too wide for bands of four widths.")
    return tuple((edges[i], edges[i + 1]) for i in range(4))


def spectrum(
    marks: pd.DataFrame, gates: Gates, edges: np.ndarray, factor: float = 1.0
) -> pd.DataFrame:
    """Energy spectra of the two windows and their difference."""
    chosen = marks[marks["passed"]]
    energy = chosen["energy"].to_numpy() * factor
    signal, _ = np.histogram(energy[chosen["signal"]], edges)
    background, _ = np.histogram(energy[chosen["background"]], edges)
    scale = gates.scale
    variance = signal + scale**2 * background
    return pd.DataFrame(
        {
            "low": edges[:-1],
            "high": edges[1:],
            "signal": signal,
            "background": background,
            "scaled_background": scale * background,
            "net": signal - scale * background,
            "net_sd": np.sqrt(np.maximum(variance, 0)),
        }
    )
