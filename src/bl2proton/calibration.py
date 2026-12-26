"""Convert pulse heights from digitizer counts to keV."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from .extraction import gaussian

AM241_KEV = 59.54
# Am-241 center of 1181.9 mV, the calibration used in my 2023 procedures.
DEFAULT_CENTER_MV = 1181.9


def gain_from_center(center_mv: float) -> float:
    """Gain in keV/V from the Am-241 peak position, Eq. 4.2."""
    if center_mv <= 0:
        raise ValueError("The Am-241 peak position must be positive.")
    return AM241_KEV / (center_mv / 1000)


def kev_per_count(range_v: float, gain_kev_per_v: float) -> float:
    """keV for one digitizer count, from the 16-bit scale of Eq. 4.4."""
    if range_v <= 0 or gain_kev_per_v <= 0:
        raise ValueError("The range and the gain must be positive.")
    return range_v / 65536 * gain_kev_per_v


@dataclass(frozen=True)
class AmFit:
    baseline: float
    height: float
    center: float
    center_sd: float
    sigma: float
    chi2: float
    dof: int
    low: float
    high: float

    @property
    def gain(self) -> float:
        return gain_from_center(self.center)

    @property
    def gain_sd(self) -> float:
        return self.gain * self.center_sd / self.center

    def curve(self, x):
        return gaussian(x, self.baseline, self.height, self.center, self.sigma * np.sqrt(2))


def fit_am241(mv: np.ndarray, counts: np.ndarray, low: float, high: float) -> AmFit:
    """Fit the 59.54 keV line with a Gaussian on a constant background."""
    mv, counts = np.asarray(mv, float), np.asarray(counts, float)
    use = (mv >= low) & (mv <= high) & np.isfinite(counts)
    if use.sum() < 8:
        raise ValueError("The fit range needs at least 8 histogram bins.")
    x, y = mv[use], counts[use]
    top = x[int(np.argmax(np.convolve(y, np.ones(5) / 5, mode="same")))]
    start = [max(float(np.percentile(y, 10)), 0), float(y.max()), top, (high - low) / 8]
    try:
        best, cov = curve_fit(
            gaussian, x, y, p0=start, sigma=np.sqrt(np.maximum(y, 1)), absolute_sigma=True,
            maxfev=8000,
        )
    except RuntimeError as error:
        raise ValueError("The Am-241 fit did not converge. Try a narrower range.") from error
    if not low < best[2] < high:
        raise ValueError("The fitted peak lies outside the chosen range.")
    chi2 = float((((y - gaussian(x, *best)) ** 2) / np.maximum(y, 1)).sum())
    return AmFit(
        baseline=float(best[0]),
        height=float(best[1]),
        center=float(best[2]),
        center_sd=float(np.sqrt(cov[2, 2])),
        sigma=float(abs(best[3]) / np.sqrt(2)),
        chi2=chi2,
        dof=len(x) - 4,
        low=float(low),
        high=float(high),
    )


def read_histogram(data: bytes | str, first_mv: float = 0.0, step_mv: float = 1.0):
    """Read an MCA histogram: one column of counts, or millivolts and counts."""
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    table = pd.read_csv(io.StringIO(text), sep=r"[,\s]+", engine="python", header=None, comment="#")
    table = table.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if table.empty or table.shape[1] > 2:
        raise ValueError("The histogram needs one column of counts or two columns, mV and counts.")
    if table.shape[1] == 2:
        return table[0].to_numpy(float), table[1].to_numpy(float)
    counts = table[0].to_numpy(float)
    return first_mv + step_mv * np.arange(len(counts)), counts
