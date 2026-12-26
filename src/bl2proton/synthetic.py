"""Make artificial BL2 files with known contents.

The files have the same layout as the real ones, so the whole analysis can be
tried without beam data. The numbers below are inputs of the generator. They
are not measurements, and a lifetime fitted to these files only shows that the
analysis gives back what was put in.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve, lfilter

from .io import MONITOR_CHANNELS, RECORD
from .lifetime import Deposit
from .settings import SAMPLES
from .trap import MARK_II, measured_length_cm


@dataclass(frozen=True)
class Truth:
    """What goes into the artificial data."""

    lifetime_s: float = 887.7
    end_length_cm: float = 1.8  # extra trap length from the two end regions
    trap_ms: float = 20.0
    extra_us: float = 94.0
    monitor_extra_us: float = 200.0
    monitor_rate: float = 700.0  # alphas and tritons per second, all detectors
    spec_height: float = 6500.0  # one proton in the spec amp channel, a.u.
    preamp_height: float = 5400.0  # one proton in the preamp channel, a.u.
    straggling: float = 0.035  # energy spread from the dead layer
    tail_fraction: float = 0.035 # protons with extra energy loss
    noise_rate: float = 0.0012  # low energy triggers per opening, flat in time
    flight_rate: float = 0.0008  # untrapped protons per opening, flat in time
    high_rate: float = 0.0002  # other pulses of any height, flat in time
    large_rate: float = 0.0003  # pulses that go over the digitizer range
    threshold: float = 1750.0  # DAQ threshold in a.u.

    @property
    def slope(self) -> float:
        """Slope of the rate ratio against trap length, per cm."""
        return 1 / (self.lifetime_s * Deposit().efficiency_velocity()[0])


DECAY = 700.0  # samples
SHAPER_STAGES = 5
SHAPER_TAU = 27.0
PREAMP_NOISE = 1350.0
DRIFT_NOISE = 20.0
SPEC_NOISE = 45.0


def _shaper() -> np.ndarray:
    """Impulse response that turns a preamp step into the spec amp pulse."""
    n = np.arange(700)
    pulse = (n / SHAPER_TAU) ** SHAPER_STAGES * np.exp(-n / SHAPER_TAU)
    # Undo the preamp decay first, then shape the clean step.
    pulse /= pulse.max()
    keep = math.exp(-1 / DECAY)
    return pulse - keep * np.concatenate([[0.0], pulse[:-1]])


SHAPER = _shaper()


def make_waveforms(
    rng: np.random.Generator, pulses: list[list[tuple[float, float]]], truth: Truth
) -> tuple[np.ndarray, np.ndarray]:
    """Digitized spec amp and preamp waveforms.

    Each entry of pulses lists (sample, energy) with the energy in protons.
    """
    count = len(pulses)
    lead = 1200  # noise before the record, so the shaped noise has settled
    length = SAMPLES + lead
    n = np.arange(length) - lead
    clean = np.zeros((count, length))
    for row, items in enumerate(pulses):
        for start, energy in items:
            after = n >= start
            clean[row, after] += energy * np.exp(-(n[after] - start) / DECAY)
    white = rng.normal(0, PREAMP_NOISE, clean.shape)
    drift = lfilter([1.0], [1.0, -math.exp(-1 / DECAY)], rng.normal(0, DRIFT_NOISE, clean.shape))
    preamp = truth.preamp_height * clean + white + drift
    spec = fftconvolve(preamp, SHAPER[None, :], axes=1)[:, :length]
    spec *= truth.spec_height / truth.preamp_height
    spec = spec[:, lead:] + rng.normal(0, SPEC_NOISE, (count, SAMPLES))
    spec += -28_700 + rng.normal(0, 25, (count, 1))
    preamp = preamp[:, lead:] + rng.normal(-1500, 350, (count, 1))
    limit = lambda v: np.clip(np.rint(v / 16) * 16, -32768, 32752).astype("<i2")  # noqa: E731
    return limit(spec), limit(preamp)


def _proton(rng, truth: Truth, size: int) -> np.ndarray:
    energy = rng.normal(1.0, truth.straggling, size)
    tail = rng.random(size) < truth.tail_fraction
    return np.where(tail, energy * (1 - 0.65 * rng.beta(1.0, 1.4, size)), energy)


def _arrival(rng, size: int) -> np.ndarray:
    """Samples at which trapped protons hit the detector.

    The door opens 22 us after the trigger. Most protons follow within a few
    microseconds and the last ones within about 12 us.
    """
    return 256 + 10 * (22.3 + 12 * rng.beta(1.6, 3.8, size))


def make_openings(rng, openings: int, mean: float, truth: Truth):
    """Pulses in each opening, and the number of trapped protons among them."""
    trapped = rng.poisson(mean, openings)
    noise = rng.poisson(truth.noise_rate, openings)
    flight = rng.poisson(truth.flight_rate, openings)
    high = rng.poisson(truth.high_rate, openings)
    large = rng.poisson(truth.large_rate, openings)
    out: list[list[tuple[float, float]]] = []
    for a, b, c, h, d in zip(trapped, noise, flight, high, large, strict=True):
        items: list[tuple[float, float]] = []
        if a:
            items += list(zip(_arrival(rng, a), _proton(rng, truth, a), strict=True))
        if b:
            items += list(
                zip(rng.uniform(-130, 1950, b), 0.25 + rng.exponential(0.03, b), strict=True)
            )
        if c:
            items += list(zip(rng.uniform(-130, 1950, c), _proton(rng, truth, c), strict=True))
        if h:
            items += list(zip(rng.uniform(-130, 1950, h), rng.uniform(1.4, 8.5, h), strict=True))
        if d:
            items += list(zip(rng.uniform(-130, 1950, d), rng.uniform(10, 30, d), strict=True))
        out.append(items)
    return out, int(trapped.sum())


def write_run(
    folder: Path,
    rng: np.random.Generator,
    series: int,
    run: int,
    electrodes: int,
    openings: int,
    truth: Truth,
    stream: int = 1,
) -> dict[str, float]:
    """Write one waveform file and the neutron monitor file that goes with it."""
    folder.mkdir(parents=True, exist_ok=True)
    flux = truth.monitor_rate * rng.normal(1.0, 0.015)
    proton_s = openings * (1e-3 * truth.trap_ms + 1e-6 * truth.extra_us)
    monitor_s = openings * (1e-3 * truth.trap_ms + 1e-6 * truth.monitor_extra_us)
    central = measured_length_cm(MARK_II.table(), electrodes, MARK_II.door + 1)
    length = central + truth.end_length_cm
    mean = truth.slope * length * flux * proton_s / openings

    pulses, protons = make_openings(rng, openings, mean, truth)
    index = np.arange(openings)
    if stream == 1:
        index = np.array([i for i, items in enumerate(pulses) if items], dtype=int)
    cycle = 1e-3 * truth.trap_ms + 1e-6 * truth.monitor_extra_us
    path = folder / f"s_{series:04d}_r_{run:06d}_{stream}.dat"
    written = 0
    with path.open("wb") as file:
        for start in range(0, len(index), 256):
            part = index[start : start + 256]
            spec, preamp = make_waveforms(rng, [pulses[i] for i in part], truth)
            records = np.zeros(len(part), dtype=RECORD)
            records["spec"], records["preamp"] = spec, preamp
            records["spec_stamp"] = records["preamp_stamp"] = part * cycle
            if stream == 1:
                height = spec.max(axis=1) - np.median(spec, axis=1)
                records = records[height > truth.threshold]
            file.write(records.tobytes())
            written += len(records)

    counts = np.zeros((MONITOR_CHANNELS, openings), dtype="<i4")
    share = np.array([0.2515, 0.2490, 0.2520, 0.2475])
    for d in range(4):
        half = 0.5 * flux * share[d] * monitor_s
        after = rng.poisson(0.004 * half)  # above the tritons
        under = rng.poisson(0.004 * half * np.array([0.5, 0.5]))  # below the two peaks
        alpha = rng.poisson(half) + under[0]
        triton = rng.poisson(half) + under[1]
        before = rng.poisson(0.02 * half)
        parts = [
            rng.multinomial(k, np.full(openings, 1 / openings))
            for k in (after, triton, alpha, before)
        ]
        sums = np.cumsum(np.cumsum(parts, axis=0), axis=1)
        counts[4 * d : 4 * d + 4] = sums[::-1]
    counts.tofile(folder / f"s_{series:04d}_r_{run:06d}_6.dat")
    return {
        "series": series,
        "run": run,
        "electrodes": electrodes,
        "trap_ms": truth.trap_ms,
        "openings": openings,
        "mean_per_opening": mean,
        "protons": protons,
        "records": written,
    }


def write_measurement(
    folder: str | Path,
    electrodes: tuple[int, ...] = (3, 4, 5, 6, 7, 8, 9),
    runs: int = 2,
    openings: int = 10_000,
    first_series: int = 9101,
    truth: Truth | None = None,
    seed: int = 2024,
    progress: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    """Write one series for each trap length. Returns the series table."""
    truth = truth or Truth()
    folder = Path(folder)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(electrodes) * runs)
    numbers = np.empty(len(order), dtype=int)
    numbers[order] = np.arange(1, len(order) + 1)
    done = 0
    for i, n in enumerate(electrodes):
        series = first_series + i
        for j in range(runs):
            run = int(numbers[i * runs + j])
            write_run(folder / f"{series}", rng, series, run, n, openings, truth)
            done += 1
            if progress:
                progress(done, len(order), f"Series {series}, run {run}")
    table = pd.DataFrame(
        {
            "series": [first_series + i for i in range(len(electrodes))],
            "electrodes": electrodes,
            "trap_ms": truth.trap_ms,
        }
    )
    table.to_csv(folder / "series.csv", index=False)
    write_am241(folder / "am241_example.csv", rng)
    note = (
        "Artificial BL2 data made by bl2proton.synthetic.\n"
        "These are not measurements.\n\n"
        f"Lifetime put in: {truth.lifetime_s} s\n"
        f"Extra trap length put in: {truth.end_length_cm} cm\n"
        f"Random seed: {seed}\n"
    )
    source = {
        "lifetime_s": truth.lifetime_s,
        "end_length_cm": truth.end_length_cm,
        "seed": seed,
        "runs_per_series": runs,
    }
    (folder / "generator.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    (folder / "READ_ME_FIRST.txt").write_text(note, encoding="utf-8")
    return table


def write_am241(path: Path, rng: np.random.Generator) -> None:
    """Write an artificial Am-241 pulse height histogram in 2 mV bins."""
    mv = np.arange(1001.0, 1400.0, 2.0)
    rate = 18 + 620 * np.exp(-0.5 * ((mv - 1181.9) / 21.0) ** 2)
    table = pd.DataFrame({"mv": mv, "counts": rng.poisson(rate)})
    path.write_text(
        "# Artificial Am-241 spectrum: mV, counts\n"
        + "\n".join(f"{a:g},{b}" for a, b in table.itertuples(index=False))
        + "\n",
        encoding="utf-8",
    )
