"""Alpha and triton counts from the four detectors of the neutron monitor.

Each detector has four thresholds and the DAQ counts every pulse above each
one: c1 and c2 below the alphas, c3 between the alphas and the tritons, c4
above the tritons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .io import NEUTRON_TYPE, DataError, read_counters
from .lifetime import Line, fit_line

DETECTORS = (1, 2, 3, 4)


def read_monitor(
    files: pd.DataFrame, neutron_type: int = NEUTRON_TYPE, damaged: dict | None = None
) -> pd.DataFrame:
    """Read the neutron files. Returns one row per run and detector.

    With a dictionary for damaged files, they are written there and left out.
    """
    rows = []
    for item in files[files["type"] == neutron_type].itertuples():
        if damaged and (item.series, item.run) in damaged:
            continue
        try:
            counts, openings = read_counters(item.path)
        except DataError as error:
            if damaged is None:
                raise
            damaged[int(item.series), int(item.run)] = str(error)
            continue
        for detector in DETECTORS:
            c1, c2, c3, c4 = (int(v) for v in counts[4 * detector - 4 : 4 * detector])
            rows.append(
                {
                    "series": item.series,
                    "run": item.run,
                    "detector": detector,
                    "openings": openings,
                    "c1": c1,
                    "c2": c2,
                    "c3": c3,
                    "c4": c4,
                }
            )
    table = pd.DataFrame(
        rows, columns=["series", "run", "detector", "openings", "c1", "c2", "c3", "c4"]
    )
    return add_counts(table)


def add_counts(table: pd.DataFrame, post_scale: float = 1.0) -> pd.DataFrame:
    """Add alphas, tritons, their ratio and the background-subtracted sum.

    post_scale is the length of the c2-c4 region over the length of the c4
    region. The standard analysis takes both as equal.
    """
    t = table.copy()
    t["pre_alpha"] = t["c1"] - t["c2"]
    t["alpha"] = t["c2"] - t["c3"]
    t["triton"] = t["c3"] - t["c4"]
    t["post_triton"] = t["c4"]
    t["monitor"] = t["c2"] - (1 + post_scale) * t["c4"]
    t["monitor_sd"] = np.sqrt(t["c2"] + (1 + post_scale) ** 2 * t["c4"])
    ordered = (t["c1"] >= t["c2"]) & (t["c2"] >= t["c3"]) & (t["c3"] >= t["c4"])
    good = ordered & (t["alpha"] > 0) & (t["triton"] > 0)
    a = t["alpha"].where(good).astype(float)
    b = t["triton"].where(good).astype(float)
    t["ratio"] = a / b
    t["ratio_sd"] = t["ratio"] * np.sqrt(1 / a + 1 / b)
    t["sigmas"] = (a - b) / np.sqrt(a + b)
    t["ordered"] = ordered
    t["review"] = ~good | (t["sigmas"].abs() >= 3)
    return t


def monitor_total(table: pd.DataFrame, post_scale: float = 1.0) -> tuple[float, float]:
    """Alphas plus tritons of all four detectors, Eq. 6.15 and 6.16."""
    c2, c4 = float(table["c2"].sum()), float(table["c4"].sum())
    return c2 - (1 + post_scale) * c4, float(np.sqrt(c2 + (1 + post_scale) ** 2 * c4))


def ratio_trend(table: pd.DataFrame, detector: int) -> Line | None:
    """Straight line through alpha/triton against run number for one detector."""
    rows = table[(table["detector"] == detector) & table["ratio"].notna()]
    if rows["run"].nunique() < 2:
        return None
    return fit_line(rows["run"], rows["ratio"], rows["ratio_sd"])
