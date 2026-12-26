"""The deep count: where every record goes and how far the proton count can move."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .counting import Count, Gates, bands_from_peak, bands_from_width, count_protons
from .settings import GAUSS, SAMPLES, TRAP


def early_window(method: str) -> tuple[float, float]:
    """A quiet window before the protons arrive, 32 µs long and 4 µs away from them."""
    return (86, 406) if method == TRAP else (226, 546)


def classes(marks: pd.DataFrame, gates: Gates) -> pd.Series:
    """One place for every record, so that the places add up to all records."""
    stop = 1 if gates.include_stop else 0
    time = marks["time"]
    start = min(gates.signal[0], gates.background[0])
    finish = max(gates.signal[1], gates.background[1]) + stop
    lowest = gates.bands[0][0] if gates.bands else 0.0
    band = marks["band"].to_numpy()
    names = np.array(["", *(_protons(k) for k in range(1, len(gates.bands) + 1))], dtype=object)
    return pd.Series(np.select(
        [~marks["found"], marks["signal"] & (band > 0), marks["signal"] & ~marks["passed"],
         marks["signal"] & (marks["energy"] < lowest), marks["signal"], marks["background"],
         time < start, time >= finish],
        ["No pulse found", names[band], "Signal window, taken out by the energy cut",
         "Signal window, below the lowest band", "Signal window, above the last band",
         "Background window only", "Before the signal window", "After the background window"],
        "Between the two windows"), index=marks.index, dtype=object)


def _protons(k: int) -> str:
    return f"{k} proton{'s' if k > 1 else ''} in the signal window"


def audit(count: Count, gates: Gates, factor: float) -> pd.DataFrame:
    """Records in each place, with their share and their average energy in keV."""
    where = classes(count.marks, gates)
    order = [*(_protons(k) for k in range(1, len(gates.bands) + 1)),
             "Signal window, below the lowest band", "Signal window, above the last band",
             "Signal window, taken out by the energy cut", "Background window only",
             "Before the signal window", "Between the two windows", "After the background window",
             "No pulse found"]
    groups = count.marks["energy"].groupby(where)
    number, energy = groups.size(), groups.mean() * factor
    total = len(count.marks)
    rows = [{"place": k, "records": int(number.get(k, 0)),
             "percent": 100 * number.get(k, 0) / max(total, 1),
             "average_kev": float(energy.get(k, np.nan))} for k in order]
    if sum(r["records"] for r in rows) != total:
        raise ValueError("Some records have no place.")
    rows.append({"place": "All records", "records": total, "percent": 100.0 if total else 0.0,
                 "average_kev": np.nan})
    rows.append({"place": "Trap openings without a record",
                 "records": int(count.total["openings"]) - total, "percent": np.nan,
                 "average_kev": np.nan})
    return pd.DataFrame(rows)


def two_counts(count: Count) -> tuple[float, float]:
    """Direct count minus the Poisson corrected count, and the error of the difference.

    Both counts use the same events, so the error of their difference is
    smaller than their own errors suggest. It follows from the event weights.
    """
    t = count.total
    if not np.isfinite(t["poisson"] + t["direct"]) or count.marks.empty:
        return np.nan, np.nan
    empty = 1 - t["net"] / t["openings"]
    each = count.marks["direct_weight"] - count.marks["timing_weight"] / empty
    return t["direct"] - t["poisson"], float(np.sqrt((each**2).sum()))


def flags(events: pd.DataFrame, marks: dict[str, pd.DataFrame], method: str) -> pd.DataFrame:
    """Records of the signal window that need a second look.

    marks holds the marks of every extracted method for the same events.
    """
    mine = marks[method]
    inside, band = mine["signal"].to_numpy(), mine["band"].to_numpy()
    tests = {"Signal window, all records": np.ones(len(events), bool),
             "Spec amp reaches the end of the digitizer range": events["spec_rail"],
             "Preamp reaches the end of the digitizer range": events["preamp_rail"]}
    if TRAP in marks:
        steps = events["trap_pulses"].to_numpy()
        tests |= {"Two or more separate steps in the preamp": steps > 1,
                  "Two or more steps, but counted as one proton": (steps > 1) & (band == 1),
                  "One step, but counted as two or more protons": (steps == 1) & (band > 1),
                  "Trapezoid without both crossings": ~events["trap_complete"].astype(bool)}
    if GAUSS in marks:
        tests["Gaussian fit without a result"] = ~events["gauss_ok"].astype(bool)
    if len(marks) > 1:
        every = np.array([m["band"].to_numpy() for m in marks.values()])
        tests["The methods see different numbers of protons"] = (every != every[0]).any(axis=0)
    return pd.DataFrame([{"question": k, "records": int((np.asarray(v, bool) & inside).sum())}
                         for k, v in tests.items()])


def variants(
    events: pd.DataFrame, runs: pd.DataFrame, method: str, gates: Gates,
    early: tuple[float, float], center: float | None, center_all: float | None,
    sigma: float | None, factor: float, number: int = 4,
    lowest: float = 0.3,
) -> pd.DataFrame:
    """The count with one choice changed at a time. A good count hardly moves.

    The error of each change is the root of the difference of the two
    variances, because the two counts share most of their events.
    """
    (a, b), (c, d) = gates.signal, gates.background
    later = max(c, b + 50)
    trials = {
        "Settings in use": {},
        "Signal window starts 20 samples earlier": {"signal": (a - 20, b)},
        "Signal window starts 20 samples later": {"signal": (a + 20, b)},
        "Signal window ends 50 samples earlier": {"signal": (a, b - 50)},
        "Signal window ends 50 samples later": {
            "signal": (a, b + 50), "background": (later, later + d - c)},
        "Longer background window": {"background": (c, min(SAMPLES, 2 * d - c))},
        "Background from before the signal window": {"background": early},
    }
    if center:
        trials |= {
            "Lowest band starts at 20 % of the peak":
                {"bands": bands_from_peak(center, 0.2, number)},
            "Lowest band starts at 40 % of the peak":
                {"bands": bands_from_peak(center, 0.4, number)},
        }
    if center_all:
        trials["Bands from the peak of all series"] = {
            "bands": bands_from_peak(center_all, lowest, number)}
    edges = [v / factor for v in (10, 30, 50, 70, 90)]
    trials["Fixed bands of 10 to 90 keV"] = {
        "bands": tuple(zip(edges[:-1], edges[1:], strict=True))}
    if center and sigma:
        try:
            trials["Bands of four widths, as in 2023"] = {
                "bands": bands_from_width(center, sigma)}
        except ValueError:
            pass
    other = ("Last sample of the windows does not count" if gates.include_stop
             else "Both end samples of the windows count")
    trials[other] = {"include_stop": not gates.include_stop}
    if gates.bands:
        trials["No energies below the lowest band"] = {
            "cut": (gates.bands[0][0], np.inf), "cut_timing": True}
        trials["No energies above the last band"] = {
            "cut": (-np.inf, gates.bands[-1][1]), "cut_timing": True}
    rows, first = [], None
    for name, change in trials.items():
        g = replace(gates, **change)
        try:
            t = count_protons(events, runs, method, g).total
        except ValueError:
            continue  # the changed windows overlap or leave the waveform
        first = first or t
        row = {"change": name}
        for key in ("poisson", "direct"):
            row |= {key: t[key], f"{key}_sd": t[f"{key}_sd"],
                    f"{key}_change": t[key] - first[key],
                    f"{key}_change_sd": float(np.sqrt(abs(
                        t[f"{key}_sd"] ** 2 - first[f"{key}_sd"] ** 2)))}
        rows.append(row)
    return pd.DataFrame(rows)


def agreement(one: pd.DataFrame, two: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Protons in one opening from two methods, for the signal window of the first.

    Returns a 5 x 5 table for 0, 1, 2, 3 and 4 or more protons, and the percent
    of the records where both methods agree.
    """
    here = one["signal"].to_numpy()
    a, b = one["band"].to_numpy()[here], two["band"].to_numpy()[here]
    table = np.zeros((5, 5), dtype=int)
    np.add.at(table, (np.minimum(a, 4), np.minimum(b, 4)), 1)
    return table, float(100 * np.mean(a == b)) if len(a) else np.nan


def outside_rates(
    count: Count, rail, gates: Gates, early: tuple[float, float], trap_ms: float,
    extra_us: float, sample_us: float,
) -> pd.DataFrame:
    """Pulses that do not belong to the arrival peak.

    Protons from decays in flight were never trapped and can arrive at any
    time. Pulses at the end of the range come from high-energy particles.
    """
    marks, openings = count.marks, count.total["openings"]
    seconds = openings * (1e-3 * trap_ms + 1e-6 * extra_us)
    before = (marks["time"] >= early[0]) & (marks["time"] < min(early[1], gates.signal[0]))
    like = marks["band"] > 0
    rows = []

    def add(name, unit, chosen, over):
        n = int(np.sum(chosen))
        ok = np.isfinite(over) and over > 0
        rows.append({"quantity": name, "records": n, "value": n / over if ok else np.nan,
                     "sd": np.sqrt(n) / over if ok else np.nan, "unit": unit})

    first = (min(early[1], gates.signal[0]) - early[0]) * sample_us * openings / 1000
    width = gates.background[1] - gates.background[0] + (1 if gates.include_stop else 0)
    second = width * sample_us * openings / 1000
    each = "per µs and 1000 openings"
    add("Records in the early window", each, before, first)
    add("Records in the background window", each, marks["background"], second)
    trapping = "per second of trapping"
    add("Proton energies in the early window", trapping, before & like, seconds)
    add("Proton energies in the background window", trapping, marks["background"] & like, seconds)
    add("Pulses at the end of the digitizer range", trapping, np.asarray(rail, bool), seconds)
    return pd.DataFrame(rows)


__all__ = ["agreement", "audit", "classes", "early_window", "flags", "outside_rates",
           "two_counts", "variants"]
