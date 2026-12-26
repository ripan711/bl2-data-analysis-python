"""Try different trapezoid filters on the same waveforms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd

from .counting import Gates, bands_from_peak, select, single_peak
from .extraction import trapezoid_measure
from .io import open_waveforms
from .settings import SAMPLES, TrapSettings


def scan_energy_filter(
    events: pd.DataFrame,
    runs: pd.DataFrame,
    settings: TrapSettings,
    rises: list[int],
    tops: list[int],
    gates: Gates,
    limit: int = 2000,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Width of the single peak and double/single ratio for each filter.

    The events keep their trapezoid times, so every filter sees the same
    signal and background events.
    """
    time = events["trap_time"].to_numpy()
    (a, b), (c, d) = gates.signal, gates.background
    near = ((time >= a) & (time < b)) | ((time >= c) & (time < d))
    chosen = events[near]
    if len(chosen) > limit:
        chosen = chosen.sample(limit, random_state=1).sort_index()
    if len(chosen) < 50:
        raise ValueError("The scan needs at least 50 events in the two time windows.")
    paths = runs.set_index("run")["path"]
    waves = np.empty((len(chosen), SAMPLES), dtype=np.float32)
    place = 0
    for run, part in chosen.groupby("run", sort=False):
        data = open_waveforms(paths[run], part["row"].to_numpy())
        waves[place : place + len(part)] = data["preamp"]
        place += len(part)
    chosen = pd.concat([part for _, part in chosen.groupby("run", sort=False)])
    rows = []
    total = len(rises) * len(tops)
    for rise in rises:
        for top in tops:
            row = {"rise": rise, "top": top, "events": len(chosen), "fwhm": np.nan,
                   "doubles": np.nan}
            if 2 * rise + top < SAMPLES:
                trial = replace(settings, energy_rise=rise, energy_top=top)
                energy = np.concatenate(
                    [
                        trapezoid_measure(waves[i : i + 256], trial)[0]["energy"]
                        for i in range(0, len(waves), 256)
                    ]
                )
                table = chosen[["run", "trap_time"]].assign(trap_energy=energy)
                peak = single_peak(table, "trap", gates)
                if peak is not None and peak.fitted:
                    bands = bands_from_peak(peak.center)
                    marks = select(table, "trap", replace(gates, bands=bands))
                    weight = marks["signal"] - gates.scale * marks["background"]
                    singles = weight[marks["band"] == 1].sum()
                    row["fwhm"] = 100 * peak.fwhm / peak.center
                    row["doubles"] = 100 * weight[marks["band"] == 2].sum() / singles
            rows.append(row)
            if progress:
                progress(len(rows), total)
    return pd.DataFrame(rows)
