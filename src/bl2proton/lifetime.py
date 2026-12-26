"""Rates, the straight line fit against trap length and the neutron lifetime."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AVOGADRO = 6.02214076e23
LITHIUM_MASS = (6.01512289, 0.00000001)  # g/mol
CROSS_SECTION = (938.5, 1.3)  # barn, 6Li(n,t) at 2200 m/s
THERMAL_VELOCITY = 220_000.0  # cm/s


@dataclass(frozen=True)
class Deposit:
    """6LiF deposit and solid angle of the neutron monitor."""

    density: float = 39.30  # microgram per square cm
    density_sd: float = 0.10
    solid_angle: float = 0.004196  # fraction of 4 pi
    solid_angle_sd: float = 0.000004

    def efficiency_velocity(self) -> tuple[float, float]:
        """Monitor efficiency times thermal velocity in cm/s, Eq. 6.20."""
        if self.density <= 0 or not 0 < self.solid_angle <= 1:
            raise ValueError("The deposit density and solid angle must be positive.")
        value = (
            2
            * self.solid_angle
            * CROSS_SECTION[0]
            * 1e-24
            * self.density
            * 1e-6
            * AVOGADRO
            * THERMAL_VELOCITY
            / LITHIUM_MASS[0]
        )
        relative = np.sqrt(
            (LITHIUM_MASS[1] / LITHIUM_MASS[0]) ** 2
            + (CROSS_SECTION[1] / CROSS_SECTION[0]) ** 2
            + (self.density_sd / self.density) ** 2
            + (self.solid_angle_sd / self.solid_angle) ** 2
        )
        return value, value * relative


@dataclass(frozen=True)
class Timing:
    """Extra time per cycle on top of the nominal trapping time."""

    proton_extra_us: float = 94.0
    monitor_extra_us: float = 200.0

    def exposure(self, trap_ms: float, openings: float) -> tuple[float, float]:
        """Proton trapping time and neutron counting time in seconds, Eq. 6.18."""
        proton = openings * (1e-3 * trap_ms + 1e-6 * self.proton_extra_us)
        monitor = openings * (1e-3 * trap_ms + 1e-6 * self.monitor_extra_us)
        return proton, monitor


def rate_ratio(protons, protons_sd, monitor, monitor_sd, proton_s, monitor_s):
    """Proton rate over alpha + triton rate with its counting uncertainty."""
    if not (np.isfinite(protons) and monitor > 0 and proton_s > 0 and monitor_s > 0):
        return np.nan, np.nan
    ratio = (protons / proton_s) / (monitor / monitor_s)
    error = np.hypot(protons_sd / proton_s, ratio * monitor_sd / monitor_s)
    return ratio, error / (monitor / monitor_s)


@dataclass(frozen=True)
class Line:
    """Weighted straight line y = intercept + slope * x."""

    intercept: float
    intercept_sd: float
    slope: float
    slope_sd: float
    covariance: float
    chi2: float
    dof: int

    def at(self, x):
        return self.intercept + self.slope * np.asarray(x, dtype=float)

    def error_at(self, x):
        x = np.asarray(x, dtype=float)
        variance = self.intercept_sd**2 + 2 * x * self.covariance + (x * self.slope_sd) ** 2
        return np.sqrt(np.maximum(variance, 0))


def fit_line(x, y, sd) -> Line:
    """Least squares line with weights 1/sd^2."""
    x, y, sd = (np.asarray(v, dtype=float) for v in (x, y, sd))
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(sd) & (sd > 0)
    x, y, sd = x[good], y[good], sd[good]
    if len(np.unique(x)) < 2:
        raise ValueError("A straight line needs at least two different positions.")
    w = 1 / sd**2
    total = w.sum()
    mx, my = (w * x).sum() / total, (w * y).sum() / total
    sxx = (w * (x - mx) ** 2).sum()
    slope = (w * (x - mx) * (y - my)).sum() / sxx
    intercept = my - slope * mx
    chi2 = (((y - intercept - slope * x) / sd) ** 2).sum()
    return Line(
        intercept=float(intercept),
        intercept_sd=float(np.sqrt(1 / total + mx**2 / sxx)),
        slope=float(slope),
        slope_sd=float(np.sqrt(1 / sxx)),
        covariance=float(-mx / sxx),
        chi2=float(chi2),
        dof=len(x) - 2,
    )


@dataclass(frozen=True)
class Lifetime:
    seconds: float
    counting_sd: float
    monitor_sd: float
    line: Line

    @property
    def sd(self) -> float:
        return float(np.hypot(self.counting_sd, self.monitor_sd))


def neutron_lifetime(length_cm, ratio, ratio_sd, deposit: Deposit) -> Lifetime:
    """Fit the ratio against trap length. The slope is 1 / (e0 v0 tau), Eq. 6.21."""
    line = fit_line(length_cm, ratio, ratio_sd)
    if line.slope <= 0:
        raise ValueError("The rate ratio does not rise with trap length.")
    value, value_sd = deposit.efficiency_velocity()
    seconds = 1 / (line.slope * value)
    return Lifetime(
        seconds=float(seconds),
        counting_sd=float(seconds * line.slope_sd / line.slope),
        monitor_sd=float(seconds * value_sd / value),
        line=line,
    )
