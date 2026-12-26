"""Closer looks at the data: stability, peak positions and pulse shapes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from .counting import Count, Gates, count_protons, select, spectrum
from .extraction import gaussian
from .io import open_waveforms
from .lifetime import Deposit, fit_line, neutron_lifetime
from .settings import SAMPLES


def window_scan(
    events: pd.DataFrame, runs: pd.DataFrame, method: str, gates: Gates, what: str, values
) -> pd.DataFrame:
    """Count again with another window edge or energy cut.

    what is "start" or "end" of the signal window, or "cut" for the lowest
    energy. The background window keeps its length and moves out of the way
    when the signal window grows into it.
    """
    rows = []
    for value in values:
        g = gates
        if what == "start":
            g = replace(g, signal=(value, g.signal[1]))
        elif what == "end":
            length = g.background[1] - g.background[0]
            low = max(value, g.background[0])
            if low + length > SAMPLES:
                continue
            g = replace(g, signal=(g.signal[0], value), background=(low, low + length))
        elif what == "cut":
            top = g.cut[1] if g.cut else np.inf
            g = replace(g, cut=(value, top), cut_timing=True)
        else:
            raise ValueError(f"Unknown scan {what}")
        if g.signal[1] <= g.signal[0] or (g.cut and g.cut[1] <= g.cut[0]):
            continue
        total = count_protons(events, runs, method, g).total
        rows.append({"value": value, **{k: total[k] for k in (
            "signal", "background", "net", "net_sd", "poisson", "poisson_sd", "direct",
            "direct_sd")}})
    return pd.DataFrame(rows)


def run_trend(events: pd.DataFrame, marks: pd.DataFrame, method: str) -> pd.DataFrame:
    """Single-proton energy, arrival time, baseline and noise of each run."""
    single = marks["signal"] & (marks["band"] == 1)
    table = pd.DataFrame({
        "run": events["run"].to_numpy(),
        "energy": np.where(single, marks["energy"], np.nan),
        "time": np.where(single, marks["time"], np.nan),
        "baseline": events[f"{method}_baseline"].to_numpy(float),
        "noise": events[f"{method}_noise"].to_numpy(float)
        if f"{method}_noise" in events else np.nan,
    })
    groups = table.groupby("run")
    count = groups["energy"].count()
    out = pd.DataFrame({"singles": count, "events": groups.size()})
    for name in ("energy", "time"):
        middle = groups[name].median()
        # Error of a median, from the middle half of the values.
        spread = (groups[name].quantile(0.75) - groups[name].quantile(0.25)) / 1.349
        out[name], out[f"{name}_sd"] = middle, 1.2533 * spread / np.sqrt(count)
    for name in ("baseline", "noise"):
        out[name] = groups[name].mean()
        out[f"{name}_sd"] = groups[name].std() / np.sqrt(groups[name].count())
    return out.reset_index()


def fit_peaks(marks: pd.DataFrame, gates: Gates, center: float, sigma: float) -> pd.DataFrame:
    """Fit a Gaussian to the one, two, three ... proton peaks of the net spectrum."""
    rows = []
    for k in range(1, len(gates.bands) + 1):
        half = 1.4 * sigma * np.sqrt(k)
        low = k * center - (1.2 if k == 1 else 1.6) * half
        high = k * center + 1.3 * half
        edges = np.linspace(low, high, 25 if k == 1 else 17)
        table = spectrum(marks, gates, edges)
        net, sd = table["net"].to_numpy(), np.maximum(table["net_sd"].to_numpy(), 1.0)
        if net.sum() < 40:
            continue
        x = (edges[1:] + edges[:-1]) / 2
        try:
            best, cov = curve_fit(
                lambda e, a, c, w: gaussian(e, 0, a, c, w), x, net,
                p0=[max(net.max(), 1), x[int(np.argmax(net))], np.sqrt(2) * sigma * np.sqrt(k)],
                sigma=sd, absolute_sigma=True, maxfev=5000)
        except (RuntimeError, ValueError):
            continue
        error = np.sqrt(np.diag(cov))
        if not (low < best[1] < high and np.isfinite(error).all()):
            continue
        width = edges[1] - edges[0]
        chi2 = float((((net - gaussian(x, 0, *best)) / sd) ** 2).sum())
        rows.append({
            "protons": k, "center": best[1], "center_sd": error[1],
            "sigma": abs(best[2]) / np.sqrt(2), "sigma_sd": error[2] / np.sqrt(2),
            "height": best[0] / width, "counts": best[0] * abs(best[2]) * np.sqrt(np.pi) / width,
            "chi2": chi2, "dof": len(x) - 3, "low": low, "high": high,
        })
    return pd.DataFrame(rows)


def leave_one_out(names, length, ratio, sd, deposit: Deposit) -> pd.DataFrame:
    """Lifetime without each of the series in turn."""
    length, ratio, sd = (np.asarray(v, float) for v in (length, ratio, sd))
    rows = []
    for i, name in enumerate(names):
        keep = np.arange(len(length)) != i
        if len(np.unique(length[keep])) < 2:
            continue
        try:
            found = neutron_lifetime(length[keep], ratio[keep], sd[keep], deposit)
        except ValueError:
            continue
        rows.append({"left_out": name, "lifetime": found.seconds, "lifetime_sd": found.counting_sd,
                     "chi2": found.line.chi2, "dof": found.line.dof})
    return pd.DataFrame(rows)


def neutron_totals(table: pd.DataFrame, post_scale: float = 1.0) -> pd.DataFrame:
    """Neutron count from the alphas, from the tritons and from both.

    Both peaks have half of the region between c2 and c4, so each loses half of
    the background. The three numbers should agree.
    """
    rows = []
    for d, part in list(table.groupby("detector")) + [("all", table)]:
        c2, c3, c4 = (float(part[k].sum()) for k in ("c2", "c3", "c4"))
        h = post_scale / 2
        rows.append({
            "detector": d,
            "from_alphas": 2 * (c2 - c3 - h * c4),
            "from_alphas_sd": 2 * np.sqrt(c2 - c3 + h**2 * c4),
            "from_tritons": 2 * (c3 - c4 - h * c4),
            "from_tritons_sd": 2 * np.sqrt(c3 - c4 + h**2 * c4),
            "from_both": c2 - (1 + post_scale) * c4,
            "from_both_sd": np.sqrt(c2 + (1 + post_scale) ** 2 * c4),
        })
    return pd.DataFrame(rows)


def pile_waveforms(
    rows: pd.DataFrame, runs: pd.DataFrame, channel: str, limit: int = 1500,
    height_bins: int = 160, time_bins: int = 256,
) -> dict[str, np.ndarray]:
    """Many waveforms on top of each other, as on a storage oscilloscope.

    Each waveform has its baseline removed. Returns a two-dimensional histogram
    and the average waveform.
    """
    if len(rows) > limit:
        rows = rows.sample(limit, random_state=1)
    paths = runs.set_index("run")["path"]
    parts = []
    for run, part in rows.groupby("run"):
        data = open_waveforms(paths[run], np.sort(part["row"].to_numpy()), patient=False)
        parts.append(data[channel].astype(np.float32))
    waves = np.concatenate(parts)
    start = waves[:, 50:400].mean(axis=1) if channel == "preamp" else np.median(waves, axis=1)
    waves -= start[:, None]
    low, high = np.percentile(waves, [0.02, 99.98])
    room = 0.06 * (high - low)
    heights = np.linspace(low - room, high + room, height_bins + 1)
    column = np.repeat(np.arange(SAMPLES)[None, :] * time_bins // SAMPLES, len(waves), axis=0)
    index = np.clip(np.digitize(waves, heights) - 1, 0, height_bins - 1)
    counts = np.bincount((index * time_bins + column).ravel(),
                         minlength=height_bins * time_bins).reshape(height_bins, time_bins)
    return {"counts": counts, "heights": heights,
            "times": np.linspace(0, SAMPLES, time_bins + 1), "average": waves.mean(axis=0),
            "number": np.array(len(waves))}


def run_rates(count: Count, monitor: pd.DataFrame, proton_s: float, monitor_s: float):
    """Proton rate and alpha + triton rate of each run, for a scatter plot."""
    neutrons = monitor.groupby("run")[["monitor", "monitor_sd", "openings"]].agg(
        {"monitor": "sum", "monitor_sd": lambda v: float(np.sqrt((v**2).sum())),
         "openings": "first"})
    t = count.runs.merge(neutrons, on="run", suffixes=("", "_monitor"))
    out = pd.DataFrame({"run": t["run"]})
    out["proton_rate"] = t["poisson"] / (proton_s * t["openings"])
    out["proton_rate_sd"] = t["poisson_sd"] / (proton_s * t["openings"])
    out["neutron_rate"] = t["monitor"] / (monitor_s * t["openings_monitor"])
    out["neutron_rate_sd"] = t["monitor_sd"] / (monitor_s * t["openings_monitor"])
    return out


__all__ = [
    "fit_line", "fit_peaks", "leave_one_out", "neutron_totals", "pile_waveforms", "run_rates",
    "run_trend", "select", "window_scan",
]
