"""Three ways to get the proton energy and arrival time from one trap opening.

1. The maximum of the spectroscopy amplifier waveform.
2. A Gaussian fitted to the same waveform.
3. Two trapezoid filters on the preamplifier waveform, a long one for the
   energy and a short one for the time.

Every function takes many waveforms at once, one per row. Energies are pulse
heights in digitizer counts (a.u.). Times are sample numbers from 0 to 2047.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d

from .settings import (
    GAUSS,
    METHODS,
    SAMPLES,
    SPEC,
    TRAP,
    GaussSettings,
    Settings,
    SpecSettings,
    TrapSettings,
)

# A 12-bit digitizer stores its largest code as 32752 in a 16-bit word.
RAIL_LOW, RAIL_HIGH = -32768, 32752


def _rows(waveforms: np.ndarray) -> np.ndarray:
    data = np.atleast_2d(np.asarray(waveforms, dtype=float))
    if data.ndim != 2 or data.shape[1] != SAMPLES:
        raise ValueError(f"Each waveform must have {SAMPLES} samples.")
    return data


# --- 1. Spec amp maximum ----------------------------------------------------


def spec_maximum(spec: np.ndarray, settings: SpecSettings) -> dict[str, np.ndarray]:
    """Height of the largest sample above the average of the rest."""
    y = _rows(spec)
    rows = np.arange(len(y))
    peak = settings.search_start + np.argmax(
        y[:, settings.search_start : settings.search_stop], axis=1
    )
    # The running sum gives the average without the peak in one step.
    total = np.concatenate([np.zeros((len(y), 1)), np.cumsum(y, axis=1)], axis=1)
    if settings.exclusion:
        left = np.clip(peak - settings.exclusion + 1, 0, SAMPLES)
        right = np.clip(peak + settings.exclusion, 0, SAMPLES)
    else:
        left = right = np.zeros(len(y), dtype=int)
    inside = total[rows, right] - total[rows, left]
    used = SAMPLES - (right - left)
    baseline = (total[:, -1] - inside) / used
    height = y[rows, peak] - baseline
    samples = np.arange(SAMPLES)[None, :]
    outside = (samples < left[:, None]) | (samples >= right[:, None])
    rest = np.where(outside, y - baseline[:, None], 0.0)
    noise = np.sqrt(np.einsum("ij,ij->i", rest, rest) / used)
    # Full width at half maximum, from the first samples below half height.
    low = y - baseline[:, None] < 0.5 * height[:, None]
    before = low & (samples < peak[:, None])
    after = low & (samples > peak[:, None])
    start = np.where(before.any(axis=1), SAMPLES - 1 - np.argmax(before[:, ::-1], axis=1), np.nan)
    stop = np.where(after.any(axis=1), np.argmax(after, axis=1), np.nan)
    return {
        "energy": height,
        "time": peak.astype(float),
        "baseline": baseline,
        "peak": y[rows, peak],
        "noise": noise,
        "snr": height / np.where(noise > 0, noise, np.nan),
        "fwhm": stop - start - 1,
        "edge": (peak == settings.search_start) | (peak == settings.search_stop - 1),
    }


# --- 2. Gaussian fit --------------------------------------------------------


def gaussian(x, y0, height, center, width):
    """The fit function of dissertation Fig. 6.3. The width is not sigma."""
    return y0 + height * np.exp(-(((x - center) / width) ** 2))


def gaussian_fit(
    spec: np.ndarray, start: dict[str, np.ndarray], settings: GaussSettings
) -> dict[str, np.ndarray]:
    """Least squares fit of one Gaussian to the largest peak of each waveform.

    This is the Levenberg-Marquardt method applied to all rows together. The
    errors are one standard deviation, taken from the scatter about the fit.
    """
    y = _rows(spec)
    count = len(y)
    peak = np.asarray(start["time"], dtype=float)

    if settings.fit_range == "whole":
        x = np.arange(SAMPLES)[None, :] - peak[:, None]
        used = np.ones_like(y, dtype=bool)
    else:
        offset = np.arange(-settings.half_range, settings.half_range + 1)
        index = peak.astype(int)[:, None] + offset
        used = (index >= 0) & (index < SAMPLES)
        y = np.take_along_axis(y, np.clip(index, 0, SAMPLES - 1), axis=1)
        x = np.broadcast_to(offset.astype(float), y.shape)
    points = used.sum(axis=1)
    not_all_used = not used.all()

    # Work in units close to one: heights per pulse height, times per width.
    unit_y = np.maximum(np.asarray(start["energy"], dtype=float), 1.0)
    unit_x = settings.start_width
    x = x / unit_x
    y = np.where(used, (y - np.asarray(start["baseline"])[:, None]) / unit_y[:, None], 0.0)

    p = np.tile([0.0, 1.0, 0.0, 1.0], (count, 1))
    damping = np.full(count, 1e-3)
    done = np.zeros(count, dtype=bool)
    low, high = settings.min_width / unit_x, settings.max_width / unit_x

    def model(q, rows):
        z = (x[rows] - q[:, 2:3]) / q[:, 3:4]
        bell = np.exp(-(z**2))
        if not_all_used:
            bell = np.where(used[rows], bell, 0.0)
        return z, bell

    def misfit(q, rows, bell):
        flat = used[rows] * q[:, 0:1] if not_all_used else q[:, 0:1]
        residual = y[rows] - flat - q[:, 1:2] * bell
        return residual, np.einsum("ij,ij->i", residual, residual)

    def curvature(q, rows, z, bell):
        common = (2 * q[:, 1:2] / q[:, 3:4]) * bell * z
        slopes = np.stack([used[rows].astype(float), bell, common, common * z], axis=1)
        return slopes, slopes @ slopes.transpose(0, 2, 1)

    active = np.arange(count)
    steps = np.zeros(count, dtype=int)
    z, bell = model(p, active)
    residual, chi2 = misfit(p, active, bell)
    for _ in range(settings.max_steps):
        steps[active] += 1
        slopes, matrix = curvature(p[active], active, z, bell)
        gradient = (slopes @ residual[:, :, None])[:, :, 0]
        damped = matrix.copy()
        diagonal = np.arange(4)
        damped[:, diagonal, diagonal] *= 1 + damping[active][:, None]
        damped[:, diagonal, diagonal] += 1e-12
        step = np.linalg.solve(damped, gradient[:, :, None])[:, :, 0]
        trial = p[active] + step
        trial[:, 3] = np.clip(np.abs(trial[:, 3]), low, high)
        z_new, bell_new = model(trial, active)
        residual_new, chi2_new = misfit(trial, active, bell_new)
        better = chi2_new <= chi2[active]
        moved = np.max(np.abs(trial - p[active]), axis=1)
        p[active] = np.where(better[:, None], trial, p[active])
        z = np.where(better[:, None], z_new, z)
        bell = np.where(better[:, None], bell_new, bell)
        residual = np.where(better[:, None], residual_new, residual)
        chi2[active] = np.where(better, chi2_new, chi2[active])
        damping[active] = np.clip(np.where(better, damping[active] / 8, damping[active] * 6),
                                  1e-9, 1e9)
        finished = (moved < 1e-5) & better
        done[active[finished]] = True
        keep = ~finished
        active, z, bell, residual = active[keep], z[keep], bell[keep], residual[keep]
        if not len(active):
            break

    everything = np.arange(count)
    z, bell = model(p, everything)
    _, matrix = curvature(p, everything, z, bell)
    scatter = chi2 / np.maximum(points - 4, 1)
    try:
        covariance = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        covariance = np.linalg.pinv(matrix)
    sd = np.sqrt(np.maximum(np.einsum("ijj->ij", covariance), 0) * scatter[:, None])
    units = np.stack([unit_y, unit_y, np.full(count, unit_x), np.full(count, unit_x)], axis=1)
    covariance = covariance * scatter[:, None, None] * units[:, :, None] * units[:, None, :]
    spread = np.where(used, y - (y.sum(axis=1) / points)[:, None], 0.0)
    total = np.einsum("ij,ij->i", spread, spread)

    center = peak + p[:, 2] * unit_x
    ok = (
        done
        & np.isfinite(p).all(axis=1)
        & (p[:, 1] > 0)
        & (center >= 0)
        & (center <= SAMPLES - 1)
        & (p[:, 3] > low * 1.0001)
        & (p[:, 3] < high * 0.9999)
    )
    return {
        "baseline": start["baseline"] + p[:, 0] * unit_y,
        "energy": p[:, 1] * unit_y,
        "time": center,
        "width": p[:, 3] * unit_x,
        "baseline_sd": sd[:, 0] * unit_y,
        "energy_sd": sd[:, 1] * unit_y,
        "time_sd": sd[:, 2] * unit_x,
        "width_sd": sd[:, 3] * unit_x,
        "covariance": covariance,
        "rmse": np.sqrt(chi2 / points) * unit_y,
        "r2": 1 - chi2 / np.where(total > 0, total, np.nan),
        "squares": chi2 * unit_y**2,
        "dof": points - 4,
        "steps": steps,
        "ok": ok,
    }


# --- 3. Trapezoid filter ----------------------------------------------------


def trapezoid(signal: np.ndarray, rise: int, top: int, decay: float) -> np.ndarray:
    """Recursive trapezoid filter of Jordanov and Knoll (1994).

    d[i] = v[i] - v[i-rise] - v[i-rise-top] + v[i-2*rise-top]
    p[i] = p[i-1] + d[i]
    s[i] = s[i-1] + p[i] + decay * d[i]

    The signal must already have its baseline removed. It is taken as zero
    before the first sample. The result is divided by decay * rise, so a pulse
    of height A gives a flat top close to A.
    """
    v = np.atleast_2d(np.asarray(signal, dtype=float))
    d = v.copy()
    for delay, sign in ((rise, -1), (rise + top, -1), (2 * rise + top, 1)):
        d[:, delay:] += sign * v[:, : v.shape[1] - delay]
    p = np.cumsum(d, axis=1)
    return np.cumsum(p + decay * d, axis=1) / (decay * rise)


def response(rise: int, top: int, decay: float) -> np.ndarray:
    """Impulse response of the filter, with the same normalization."""
    pulse = np.zeros(2 * rise + top + 1)
    pulse[0] = 1.0
    return trapezoid(pulse, rise, top, decay)[0]


@dataclass
class TrapCurves:
    """Everything needed to draw the filter for a few openings."""

    signal: np.ndarray
    energy: np.ndarray
    time: np.ndarray


def _slope(curve: np.ndarray, center: np.ndarray, half: int) -> np.ndarray:
    """Slope of a straight line through 2*half+1 samples about each center."""
    offset = np.arange(-half, half + 1)
    index = np.clip(np.rint(center).astype(int)[:, None] + offset, 0, SAMPLES - 1)
    return (np.take_along_axis(curve, index, axis=1) @ offset) / np.sum(offset**2)


def trapezoid_measure(
    preamp: np.ndarray, settings: TrapSettings
) -> tuple[dict[str, np.ndarray], TrapCurves]:
    """Energy from the middle of the long trapezoid, time from the short one."""
    y = _rows(preamp)
    rows = np.arange(len(y))
    baseline = y[:, settings.baseline_start : settings.baseline_stop].mean(axis=1)
    v = y - baseline[:, None]
    long = trapezoid(v, settings.energy_rise, settings.energy_top, settings.decay)
    short = trapezoid(v, settings.time_rise, settings.time_top, settings.decay)

    # Energy. Go down from the maximum to 70 percent on both sides and read the
    # trapezoid halfway between the two crossings.
    peak = np.argmax(long, axis=1)
    height = long[rows, peak]
    samples = np.arange(SAMPLES)
    below = long < settings.crossing * height[:, None]
    before = below & (samples[None, :] < peak[:, None])
    after = below & (samples[None, :] > peak[:, None])
    first = np.where(before.any(axis=1), SAMPLES - 1 - np.argmax(before[:, ::-1], axis=1), -1)
    last = np.where(after.any(axis=1), np.argmax(after, axis=1) - 1, -1)
    complete = (first >= 0) & (last >= 0) & (height > 0)
    middle = np.where(complete, (first + last) / 2, peak)
    left = np.floor(middle).astype(int)
    right = np.ceil(middle).astype(int)
    energy = 0.5 * (long[rows, left] + long[rows, right])

    # Time. A step at sample n gives a filter maximum at n + rise - 1.
    top = np.argmax(short, axis=1).astype(float)
    delay = settings.time_rise - 1 + settings.time_top / 2
    time = top - delay if settings.time_reference == "step" else top

    # The two legs should have equal and opposite slopes for a clean pulse.
    leg = settings.energy_rise + settings.energy_top
    half = max(2, settings.energy_rise // 4)
    steepness = np.where(np.abs(energy) > 0, np.abs(energy), 1) / settings.energy_rise
    raw = y[:, settings.baseline_start : settings.baseline_stop]
    noise = raw.std(axis=1)
    quiet = long[:, settings.baseline_start : settings.baseline_stop]
    filter_noise = quiet.std(axis=1)
    x = np.arange(settings.baseline_start, settings.baseline_stop, dtype=float)
    x -= x.mean()
    drift = raw @ x / np.sum(x**2) if len(x) > 1 else np.zeros(len(y))
    after_pulse = samples[None, :] > (middle + leg + settings.energy_top / 2)[:, None]
    undershoot = np.where(
        after_pulse.any(axis=1), np.where(after_pulse, long, np.inf).min(axis=1), np.nan
    )

    # Separate steps show up as separate maxima of the short filter.
    reach = 2 * settings.time_rise + settings.time_top
    height_short = short[rows, np.argmax(short, axis=1)]
    limit = np.maximum(
        0.4 * height_short,
        5 * short[:, settings.baseline_start : settings.baseline_stop].std(axis=1),
    )
    summit = (short == maximum_filter1d(short, reach + 1, axis=1)) & (short > limit[:, None])
    pulses = summit.sum(axis=1)
    first_summit = np.argmax(summit, axis=1)
    later = summit & (samples[None, :] > first_summit[:, None])
    gap = np.where(pulses > 1, np.argmax(later, axis=1) - first_summit, np.nan)

    def crossing(outer, inner):
        """Position of the crossing level between two neighbouring samples."""
        a = long[rows, np.clip(outer, 0, SAMPLES - 1)]
        b = long[rows, np.clip(inner, 0, SAMPLES - 1)]
        part = (settings.crossing * height - a) / np.where(b != a, b - a, np.nan)
        return np.where(complete, outer + (inner - outer) * part, np.nan)

    rising = _slope(long, middle - leg / 2, half) / steepness
    falling = _slope(long, middle + leg / 2, half) / steepness
    flat = _slope(long, middle, max(2, settings.energy_top // 4)) / steepness

    return (
        {
            "energy": energy,
            "time": time,
            "baseline": baseline,
            "maximum": height,
            "maximum_sample": peak.astype(float),
            "level": settings.crossing * height,
            "first_exact": crossing(first, first + 1),
            "last_exact": crossing(last + 1, last),
            "time_height": height_short,
            "time_maximum": top,
            "noise": noise,
            "filter_noise": filter_noise,
            "snr": energy / np.where(filter_noise > 0, filter_noise, np.nan),
            "drift": drift,
            "undershoot": undershoot,
            "pulses": pulses,
            "gap": gap,
            "middle": middle,
            "first": np.where(complete, first, np.nan),
            "last": np.where(complete, last, np.nan),
            "rising": rising,
            "falling": falling,
            "flat": flat,
            "ok": complete,
        },
        TrapCurves(v, long, short),
    )


# --- Any of the three -------------------------------------------------------

_PAIRS = (
    (0, 1, "y0_a"), (0, 2, "y0_x0"), (0, 3, "y0_w"), (1, 2, "a_x0"), (1, 3, "a_w"), (2, 3, "x0_w"),
)


def extract(
    spec: np.ndarray, preamp: np.ndarray, settings: Settings, methods: tuple[str, ...] = METHODS
) -> dict[str, np.ndarray]:
    """Run the chosen methods. Returns a flat table with one value per opening.

    The meaning of every column is in docs/Tables.md.
    """
    unknown = set(methods) - set(METHODS)
    if unknown or not methods:
        raise ValueError("Choose at least one of the three extraction methods.")
    spec, preamp = np.atleast_2d(spec), np.atleast_2d(preamp)
    out: dict[str, np.ndarray] = {
        "spec_rail": (spec.max(axis=1) >= RAIL_HIGH) | (spec.min(axis=1) <= RAIL_LOW),
        "preamp_rail": (preamp.max(axis=1) >= RAIL_HIGH) | (preamp.min(axis=1) <= RAIL_LOW),
    }
    if SPEC in methods or GAUSS in methods:
        a = spec_maximum(spec, settings.spec)  # also the starting point of the fit
    if SPEC in methods:
        out.update({f"spec_{key}": value for key, value in a.items()})
    if GAUSS in methods:
        b = gaussian_fit(spec, a, settings.gauss)
        ok = b["ok"]
        noise = np.where(a["noise"] > 0, a["noise"], np.nan)
        columns = {
            name: b[name]
            for name in ("energy", "energy_sd", "time", "time_sd", "width", "width_sd",
                         "baseline", "baseline_sd")
        }
        columns |= {
            "fwhm": 2 * np.sqrt(np.log(2)) * b["width"],
            "area": b["energy"] * b["width"] * np.sqrt(np.pi),
            "rmse": b["rmse"],
            "r2": b["r2"],
            "chi2_dof": b["squares"] / b["dof"] / noise**2,
        }
        columns |= {f"cov_{name}": b["covariance"][:, i, j] for i, j, name in _PAIRS}
        out.update({f"gauss_{key}": np.where(ok, value, np.nan)
                    for key, value in columns.items()})
        out["gauss_steps"] = b["steps"]
        out["gauss_ok"] = ok
    if TRAP in methods:
        c, _ = trapezoid_measure(preamp, settings.trap)
        c["complete"] = c.pop("ok")
        out.update({f"trap_{key}": value for key, value in c.items()})
    return out
