"""Everything the pages share.

The sidebar holds one choice of method, units and counting. Each page asks this
module for its numbers, so a change in one place reaches every plot and table.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time as clock
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from bl2proton import tables
from bl2proton.calibration import DEFAULT_CENTER_MV, gain_from_center, kev_per_count
from bl2proton.counting import (
    Count,
    Gates,
    Peak,
    bands_from_peak,
    bands_from_width,
    count_protons,
    presets,
    single_peak,
)
from bl2proton.deep import early_window
from bl2proton.example import download_example
from bl2proton.io import MONITOR_CHANNELS, NEUTRON_TYPE, PROTON_TYPE, RECORD_BYTES
from bl2proton.lifetime import (
    Deposit,
    Lifetime,
    Timing,
    neutron_lifetime,
    rate_ratio,
)
from bl2proton.monitor import add_counts, monitor_total
from bl2proton.process import (
    add_methods,
    load_analysis,
    methods_in,
    methods_to_repeat,
    read_measurement,
    save_analysis,
    with_waveforms,
)
from bl2proton.settings import GAUSS, METHOD_NAMES, METHODS, SPEC, TRAP, Settings
from bl2proton.trap import (
    MARK_II,
    NONLINEARITY,
    TRAPS,
    average_length_cm,
    measured_length_cm,
)
from bl2proton.units import BIN, COUNTS, KEV, MICRO, SAMPLE, EnergyUnit, TimeUnit

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "example_data"
REPOSITORY = "https://github.com/ripan711/bl2-data-analysis-python"
_one_at_a_time = threading.Lock()
STANDARD = "Standard analysis v0.4"
COUNTING = {"poisson": "Timing spectrum, Poisson corrected",
            "direct": "Direct count from the energy peaks"}
TIME_NAMES = {MICRO: "µs", BIN: "Bins", SAMPLE: "Samples"}
ENERGY_NAMES = {KEV: "keV", COUNTS: "a.u."}
CUTS = {"off": "No cut", "both": "Both counts", "energy": "Energy spectrum only"}
BANDS = {"series": "Peak of each series", "all": "Peak of all series",
         "width": "Peak ± 4 widths, as in 2023", "fixed": "My own edges"}
# Areal density of the 6LiF deposits in µg/cm² and its uncertainty.
DEPOSITS = {"40-H6": (39.30, 0.10), "30-H5": (28.55, None), "20-H6": (19.90, None)}


def online() -> bool:
    """True for the public version, which dashboard/online.py starts.

    It shows the synthetic data only and never reads or writes other folders.
    """
    return os.environ.get("BL2_ONLINE") == "1"


def store() -> dict:
    return st.session_state.setdefault("store", {})


def get(name: str, default=None):
    return store().get(name, default)


def put(name: str, value) -> None:
    store()[name] = value


def control(widget, label: str, name: str, default, to=None, back=None, tag="", options=None,
            after=None, **kw):
    """A widget whose value lives in the store and survives a page change.

    to and back convert between the stored value and the value on screen. after
    runs when the person changes the value.
    """
    values = store()
    values.setdefault(name, default)
    if options is not None:
        options = list(options)
        if values[name] not in options and to is None:
            values[name] = default if default in options else options[0]
        kw["options"] = options
    key = f"w:{name}:{tag}"
    shown = to(values[name]) if to else values[name]
    if "min_value" in kw:
        shown = max(kw["min_value"], shown)
    if "max_value" in kw:
        shown = min(kw["max_value"], shown)
    st.session_state[key] = shown

    def changed():
        new = st.session_state[key]
        values[name] = back(new) if back else new
        if after:
            after()

    widget(label, key=key, on_change=changed, **kw)
    return values[name]


# --- Data -------------------------------------------------------------------


@dataclass
class Data:
    events: pd.DataFrame
    runs: pd.DataFrame
    monitor: pd.DataFrame
    settings: Settings
    folder: str
    stream: int
    token: int
    source: dict | None
    neutron_type: int = NEUTRON_TYPE
    seconds: float = 0.0  # time that the extraction took
    left_out: pd.DataFrame | None = None  # damaged runs and the reasons

    @property
    def methods(self) -> tuple[str, ...]:
        return methods_in(self.events) if len(self.events) else ()


def data() -> Data | None:
    return st.session_state.get("data")


def methods() -> tuple[str, ...]:
    """Extraction methods that the loaded events have."""
    return data().methods if data() is not None else ()


def has_protons() -> bool:
    return data() is not None and len(data().events) > 0


def has_neutrons() -> bool:
    return data() is not None and len(data().monitor) > 0


def settings() -> Settings:
    return st.session_state.setdefault("settings", Settings())


def set_settings(new: Settings) -> None:
    """Take new settings. Digitizer values reach all results at once.

    The waveform settings wait for a new extraction.
    """
    new.check()
    d = data()
    if d is not None and d.settings.digitizer != new.digitizer:
        runs = d.runs
        openings = new.digitizer.openings_per_run
        if d.settings.digitizer.openings_per_run != openings:
            alone = (runs["neutron_openings"] == 0) & (runs["type"] != 5)
            if (runs.loc[alone, "records"] > openings).any():
                raise ValueError("A run has more events than this number of trap openings.")
            runs = runs.assign(openings=runs["openings"].mask(alone, openings))
        used = replace(d.settings, digitizer=new.digitizer)
        st.session_state["data"] = replace(d, runs=runs, settings=used, token=_token())
    st.session_state["settings"] = new


def to_extract() -> tuple[str, ...]:
    """Loaded methods whose results still belong to the old settings."""
    if not has_protons():
        return ()
    return tuple(m for m in methods_to_repeat(data().settings, settings()) if m in methods())


def is_stale() -> bool:
    return bool(to_extract())


def _token() -> int:
    st.session_state["token"] = st.session_state.get("token", 0) + 1
    st.session_state["cache"] = {}
    return st.session_state["token"]


SERIES_NUMBERS = ("electrodes", "trap_ms", "first_electrode", "length_cm", "factor", "setting")


def tidy_series(table: pd.DataFrame, numbers: list[int]) -> pd.DataFrame:
    """The series table with all its columns in the right order."""
    out = pd.DataFrame({"series": numbers})
    if "series" in table and not table["series"].duplicated().any():
        out = out.merge(table, on="series", how="left")
    if "use" in out:
        out["use"] = out["use"].map(lambda v: str(v).lower() not in ("false", "0"))
    else:
        out["use"] = True
    for name in SERIES_NUMBERS:
        values = out[name] if name in out else pd.Series(np.nan, index=out.index)
        out[name] = pd.to_numeric(values, errors="coerce").astype(float)
    out["note"] = out["note"].fillna("").astype(str) if "note" in out else ""
    out["series"] = out["series"].astype(int)
    return out[["use", "series", *SERIES_NUMBERS, "note"]].reset_index(drop=True)


def series_table(folder: Path, numbers: list[int]) -> pd.DataFrame:
    """Electrodes and trapping time, from series.csv when the folder has one."""
    path = folder / "series.csv"
    known = pd.read_csv(path) if path.exists() else pd.DataFrame()
    return tidy_series(known, numbers)


def load_files(
    files: pd.DataFrame, folder: Path, extraction: tuple[str, ...] = METHODS, what: str = "both",
    proton_type: int = PROTON_TYPE, neutron_type: int = NEUTRON_TYPE, chosen=None,
    every_opening: bool | None = None, progress=None, keep: bool = False,
) -> None:
    """Read the chosen runs and make them the data of the dashboard.

    With keep = True the series that are already here stay, and a series that
    is read again replaces its old version.
    """
    start = clock.perf_counter()
    old = data() if keep and can_keep() else None
    if old is not None:
        problem = keep_problem(extraction, what, proton_type)
        if problem:
            raise ValueError(problem)
    left_out: list[dict] = []
    events, runs, monitor = read_measurement(
        files, settings(), extraction, what, proton_type, neutron_type, chosen, every_opening,
        progress, left_out)
    note = folder / "generator.json"
    source = json.loads(note.read_text(encoding="utf-8")) if note.exists() else None
    series = series_table(folder, sorted(runs["series"].unique()))
    fresh = {int(v) for v in series["series"]}
    lost = pd.DataFrame(left_out)
    kept = {}
    if old is not None:
        def stay(table):
            return table[~table["series"].isin(fresh)] if len(table) else table

        kept = {k: get(k) for k in store() if k.startswith("cut:")}
        off = {(a, b) for a, b in runs_off() if a not in fresh}
        parts = [(stay(old.events), events), (stay(old.runs), runs), (stay(old.monitor), monitor)]
        events, runs, monitor = (_join(a, b) for a, b in parts)
        # What was typed for a series that is read again stays too.
        typed = series_info().set_index("series")
        again = [v for v in series["series"] if v in typed.index and v not in _known(folder)]
        series = pd.concat([stay(series_info()), series[~series["series"].isin(again)],
                            series_info()[series_info()["series"].isin(again)]])
        if old.left_out is not None and len(old.left_out):
            lost = _join(stay(old.left_out), lost)
    install(events, runs, monitor, series, settings(), str(folder), proton_type, source,
            neutron_type, clock.perf_counter() - start, lost)
    if old is not None:
        for name, value in kept.items():
            put(name, value)
        st.session_state["runs_off"] = off
        put("series", max(fresh))


def _join(one: pd.DataFrame, two: pd.DataFrame) -> pd.DataFrame:
    parts = [t for t in (one, two) if len(t)]
    return pd.concat(parts, ignore_index=True) if parts else two


def _known(folder: Path) -> set[int]:
    """Series that the file series.csv of this folder describes."""
    path = folder / "series.csv"
    return set(pd.read_csv(path)["series"].astype(int)) if path.exists() else set()


def can_keep() -> bool:
    """True when there are measured series. The example data never stay."""
    d = data()
    return d is not None and d.source is None


def keep_problem(extraction, what: str, proton_type: int) -> str:
    """Why new files cannot join the series that are here, or an empty text.

    All series of one lifetime need the same extraction, so nothing is mixed
    without a word.
    """
    if what == "neutron" or not has_protons():
        return ""
    end = (" Or switch off \"Keep the series that are already read\" to start again with the new "
           "files only.")
    d = data()
    if is_stale() or d.settings.digitizer != settings().digitizer:
        return ("The waveform settings are not the ones of the series that are here. Extract those "
                "again first, or put the old values back." + end)
    if (d.stream == 5) != (proton_type == 5):
        return "_5 files hold every opening and cannot be counted together with the others." + end
    if set(extraction) != set(methods()):
        return ("The series that are here have energy and time from: "
                + ", ".join(METHOD_NAMES[m] for m in methods())
                + ". Choose the same methods for the new files." + end)
    return ""


def install(events, runs, monitor, series, used: Settings, folder, stream, source,
            neutron_type=NEUTRON_TYPE, seconds=0.0, left_out=None) -> None:
    st.session_state["data"] = Data(events, runs, monitor, used, folder, int(stream), _token(),
                                    source, int(neutron_type), seconds, left_out)
    st.session_state["series"] = series.reset_index(drop=True)
    st.session_state["runs_off"] = set()
    st.session_state["saved_to"] = ""
    for key in ("scan_result", "archive", "table_file", "pile"):
        st.session_state.pop(key, None)
    numbers = [int(s) for s in series["series"]]
    if get("series") not in numbers:
        longest = series.sort_values("electrodes", na_position="first")["series"]
        put("series", int(longest.iloc[-1]))
    for m in METHODS:
        put(f"cut:{m}", "off")
    have = methods()
    if have and get("method", SPEC) not in have:
        put("method", have[0])
    if stream == 5 and have:
        try:
            _cut_for_every_opening()
        except ValueError:
            pass  # the windows are wrong, and each page says so


def needs_cut(m: str) -> bool:
    """True for _5 files without an energy cut on the timing spectrum.

    Every opening is in a _5 file, so without a cut the timing spectrum counts
    the largest noise sample of each empty opening.
    """
    return has_protons() and data().stream == 5 and get(f"cut:{m}", "off") != "both"


def _cut_for_every_opening() -> None:
    """Start a _5 file with a cut just below the single protons."""
    for m in methods():
        found = peak(m)
        if found is not None:
            put(f"cut:{m}", "both")
            put(f"cut:{m}:low", 0.30 * found.center)
            put(f"cut:{m}:high", 100_000.0)


def open_saved(folder: str | Path) -> None:
    """Open an analysis that was saved from the dashboard or a script."""
    _use_tables(*load_analysis(folder), folder)


def _use_tables(tables: dict, used: Settings, folder: str | Path) -> None:
    runs = tables["runs"].copy()
    monitor = tables.get("monitor")
    if monitor is None:
        monitor = pd.DataFrame(
            columns=["series", "run", "detector", "openings", "c1", "c2", "c3", "c4"])
    if "neutron_openings" not in runs:  # saved by version 2.0
        first = monitor.groupby(["series", "run"])["openings"].first()
        keys = list(zip(runs["series"], runs["run"], strict=True))
        runs["neutron_openings"] = [int(first.get(k, 0)) for k in keys]
        runs["neutron_file"] = runs["neutron_path"] = ""
    for name in ("file", "neutron_file"):
        runs[name] = runs[name].fillna("")
    set_settings(used)
    install(tables["events"], runs, monitor,
            tidy_series(tables["series"], sorted(int(v) for v in runs["series"].unique())), used,
            str(folder), int(runs["type"].iloc[0]),
            tables["truth"].iloc[0].to_dict() if "truth" in tables else None,
            left_out=tables.get("left_out"))
    for name in ("trap.json", "choices.json"):  # version 2.1 had only the trap
        place = Path(folder).expanduser() / name
        if place.exists():
            use_choices(place.read_text(encoding="utf-8"))


def has_example() -> bool:
    return (EXAMPLE / "analysis" / "settings.yaml").exists()


def make_example(progress=None) -> None:
    """Make the synthetic data in example_data with scripts/make_example_data.py."""
    command = [sys.executable, str(ROOT / "scripts" / "make_example_data.py"), str(EXAMPLE)]
    last = []
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as job:
        try:
            for line in job.stdout:
                last = [*last[-14:], line.rstrip()]
                step, _, text = line.strip().partition(" ")
                part, _, total = step.partition("/")
                if progress and part.isdigit() and total.isdigit():
                    progress(int(part) / int(total), text)
        finally:
            if job.poll() is None:
                job.terminate()
    if not has_example():
        raise RuntimeError("\n".join(last))


def get_example(progress=None) -> None:
    """Download the finished synthetic data. Two visitors at once wait for one download."""
    with _one_at_a_time:
        if not has_example():
            download_example(EXAMPLE, progress)


@st.cache_resource(show_spinner=False)
def _shared_example() -> tuple[dict, Settings]:
    return load_analysis(EXAMPLE / "analysis")


def open_example() -> None:
    if online():  # all visitors use one copy in the memory
        _use_tables(*_shared_example(), EXAMPLE / "analysis")
    else:
        open_saved(EXAMPLE / "analysis")


def missing_files() -> int:
    """Number of runs whose waveform files are not on this computer."""
    return len(data().runs) - len(with_waveforms(data().runs))


def extract_again(progress=None) -> None:
    """Repeat the extraction where the settings have changed, keeping all choices."""
    d = data()
    start = clock.perf_counter()
    events = add_methods(d.events, d.runs, settings(), to_extract(), progress)
    st.session_state["data"] = replace(d, events=events, settings=settings(), token=_token(),
                                       seconds=clock.perf_counter() - start)


def extract_more(more: tuple[str, ...], progress=None) -> None:
    """Add extraction methods to the events that are already here."""
    d = data()
    start = clock.perf_counter()
    events = add_methods(d.events, d.runs, d.settings, more, progress)
    st.session_state["data"] = replace(d, events=events, token=_token(),
                                       seconds=clock.perf_counter() - start)


def series_info() -> pd.DataFrame:
    return st.session_state["series"]


def set_series_info(table: pd.DataFrame) -> None:
    st.session_state["series"] = tidy_series(table, [int(v) for v in table["series"]])


def runs_off() -> set:
    return st.session_state.setdefault("runs_off", set())


def used_runs(series: int) -> pd.DataFrame:
    rows = data().runs[data().runs["series"] == series]
    off = runs_off()
    return rows[np.array([(series, int(r)) not in off for r in rows["run"]], dtype=bool)]


def series_name(series: int, short: bool = False) -> str:
    row = series_info().set_index("series").loc[series]
    text = f"Series {series}"
    if np.isfinite(row["electrodes"]) and row["electrodes"] > 0:
        text += f", {int(row['electrodes'])} electrodes"
    if not short and np.isfinite(row["trap_ms"]) and row["trap_ms"] > 0:
        text += f", {row['trap_ms']:g} ms"
    return text


# --- Trap -------------------------------------------------------------------

OTHER_TRAP = "Another trap"
LENGTHS = {"table": "Sum of the lengths in the table",
           "average": "Electrodes × (one electrode + one spacer)"}
TRAP_CHOICES = ("trap", "length_source", "electrode_mm", "spacer_mm", "door", "nonlinearity")


def trap() -> str:
    return get("trap", MARK_II.name)


def use_trap() -> None:
    """Fill in the lengths of the chosen trap."""
    chosen = TRAPS.get(trap())
    if chosen is None:
        return
    put("electrode_mm", chosen.electrode_mm)
    put("spacer_mm", chosen.spacer_mm)
    put("door", chosen.door)
    put("lengths", chosen.table())
    st.session_state["lengths_version"] = st.session_state.get("lengths_version", 0) + 1
    put("length_source", "table" if chosen.measured else "average")


def fill_lengths() -> None:
    """Put the typed electrode and spacer into the length table.

    The measured Mark II table stays as it is. The other tables hold nothing
    but these two numbers, so they follow them.
    """
    chosen = TRAPS.get(trap())
    if chosen is not None and chosen.measured:
        return
    table = length_table().copy()
    table["electrode_mm"], table["spacer_mm"] = get("electrode_mm"), get("spacer_mm")
    table.loc[table.index[-1:], "spacer_mm"] = 0.0
    put("lengths", table)
    st.session_state["lengths_version"] = st.session_state.get("lengths_version", 0) + 1


def length_table() -> pd.DataFrame:
    table = get("lengths")
    return table if table is not None else TRAPS.get(trap(), MARK_II).table()


def first_electrode(row) -> int:
    value = row["first_electrode"]
    return int(value) if np.isfinite(value) else int(get("door", MARK_II.door)) + 1


def trap_length(row) -> tuple[float, str]:
    """Length of the central trap in cm, and what is wrong if there is none."""
    if np.isfinite(row["length_cm"]) and row["length_cm"] > 0:
        return float(row["length_cm"]), ""
    count = row["electrodes"]
    if not (np.isfinite(count) and count > 0):
        return np.nan, "Number of electrodes is missing"
    try:
        if get("length_source", "table") == "table":
            return measured_length_cm(length_table(), int(count), first_electrode(row)), ""
        return average_length_cm(
            float(count), float(get("electrode_mm", MARK_II.electrode_mm)),
            float(get("spacer_mm", MARK_II.spacer_mm))), ""
    except ValueError as error:
        return np.nan, str(error).rstrip(".")


def ratio_factor(row) -> tuple[float, float, str]:
    """Factor for the proton to neutron ratio, its error, and a remark."""
    if np.isfinite(row["factor"]) and row["factor"] > 0:
        return float(row["factor"]), 0.0, ""
    if not get("nonlinearity", False) or trap() not in NONLINEARITY:
        return 1.0, 0.0, ""
    known = NONLINEARITY[trap()]
    count = row["electrodes"]
    if np.isfinite(count) and int(count) in known:
        return *known[int(count)], ""
    return 1.0, 0.0, "No nonlinearity factor for this trap length"


# --- Choices ----------------------------------------------------------------


def method() -> str:
    have = methods()
    chosen = get("method", SPEC)
    return chosen if chosen in have or not have else have[0]


def counting() -> str:
    return get("counting", "poisson")


def active_series() -> int:
    return int(get("series"))


def time_unit() -> TimeUnit:
    return TimeUnit.of(get("time_unit", MICRO), settings().digitizer)


def windows(m: str):
    return get(f"windows:{m}") or presets(m)[STANDARD]


def _cached(key, make):
    cache = st.session_state.setdefault("cache", {})
    if key not in cache:
        if len(cache) > 400:
            cache.clear()
        cache[key] = make()
    return cache[key]


def _runs_key(series: int | None = None):
    return tuple(sorted(k for k in runs_off() if series is None or k[0] == series))


def _rows(series: int) -> pd.DataFrame:
    """Events of one series, without the runs that were switched off."""
    def make():
        e = data().events
        places = np.flatnonzero(e["series"].to_numpy() == series)
        if len(places) and places[-1] - places[0] + 1 == len(places):
            e = e.iloc[places[0]:places[-1] + 1]  # a view, so the events are not copied
        else:
            e = e.iloc[places]
        off = [r for s, r in runs_off() if s == series]
        return e[~e["run"].isin(off)] if off else e

    return _cached(("rows", data().token, series, _runs_key(series)), make)


def plain_gates(m: str) -> Gates:
    signal, background = windows(m)
    return Gates(signal, background, bool(get("include_stop", True)))


def early(m: str) -> tuple[float, float]:
    """Quiet window before the protons arrive, used only by the deep count."""
    return tuple(get(f"early:{m}") or early_window(m))


def peak(m: str, series: int | None = None) -> Peak | None:
    """Single-proton peak of one series, or of all of them together."""
    gates = plain_gates(m)
    gates.check()

    def make():
        if series is None and not runs_off():
            rows = data().events
        elif series is None:
            rows = pd.concat([_rows(int(s)) for s in series_info()["series"]])
        else:
            rows = _rows(series)
        return single_peak(rows, m, gates)

    return _cached(("peak", data().token, m, series, gates, _runs_key(series)), make)


def center(m: str, series: int | None) -> float | None:
    """Peak position to use for the bands. Falls back to the pooled peak."""
    found = peak(m, series) if series is not None else None
    if found is None or not found.fitted:
        found = peak(m) or found
    return found.center if found else None


def factor(m: str) -> float:
    """keV for one count of this method."""
    gain = get("gain") or gain_from_center(DEFAULT_CENTER_MV)
    base = kev_per_count(settings().digitizer.spec_range_v, gain)
    if m == SPEC:
        return base
    if get(f"scale:{m}", "same" if m == GAUSS else "match") == "same":
        return base
    if get(f"scale:{m}", "match") == "manual":
        return float(get(f"scale:{m}:value", base))
    # Without the spec amp maximum, the Gaussian fit has the same scale.
    known = next((k for k in (SPEC, GAUSS) if k in methods()), None)
    if known is None or m not in methods():
        return base
    try:
        a, b = peak(known), peak(m)
    except ValueError:
        return base
    return base * a.center / b.center if a and b else base


def scale_is_known(m: str) -> bool:
    """False when the preamp energies have no way to a keV scale."""
    return m != TRAP or get("scale:trap", "match") == "manual" or bool(
        {SPEC, GAUSS} & set(methods()))


def energy_unit(m: str | None = None) -> EnergyUnit:
    return EnergyUnit(get("energy_unit", KEV), factor(m or method()))


# Own band edges stay in keV when the calibration changes. These are the bands of
# my Igor procedures.
KEV_EDGES = (10.0, 30.0, 50.0, 70.0, 90.0)


def gates(m: str, series: int) -> Gates:
    """Windows, cut and proton bands for one method and one series."""
    g = plain_gates(m)
    g.check()
    cut_mode = get(f"cut:{m}", "off")
    cut = None
    if cut_mode != "off":
        cut = (get(f"cut:{m}:low", 1000.0), get(f"cut:{m}:high", 60000.0))
    mode = get(f"bands:{m}", "series")
    if mode == "fixed":
        edges = [v / factor(m) for v in get(f"bands:{m}:edges") or KEV_EDGES]
        bands = tuple((edges[i], edges[i + 1]) for i in range(len(edges) - 1))
    elif mode == "width":
        found = peak(m, series)
        if found is None or not found.fitted:
            found = peak(m)
        bands = bands_from_width(found.center, found.sigma) if found else ()
    else:
        c = center(m, series if mode == "series" else None)
        lowest, number = float(get("bands:lowest", 0.30)), int(get("bands:number", 4))
        bands = bands_from_peak(c, lowest, number) if c else ()
    g = replace(g, cut=cut, cut_timing=cut_mode == "both", bands=bands)
    g.check()
    return g


def timing() -> Timing:
    return Timing(float(get("proton_extra", 94.0)), float(get("monitor_extra", 200.0)))


def deposit() -> Deposit:
    d = Deposit()
    return Deposit(
        float(get("density", d.density)),
        float(get("density_sd", d.density_sd)),
        float(get("solid", d.solid_angle * 1e3)) * 1e-3,
        float(get("solid_sd", d.solid_angle_sd * 1e3)) * 1e-3,
    )


# --- Results ----------------------------------------------------------------


def count(m: str, series: int, runs: pd.DataFrame | None = None) -> Count:
    g = gates(m, series)
    chosen = used_runs(series) if runs is None else runs
    key = ("count", data().token, m, series, g, tuple(chosen["run"]), tuple(chosen["openings"]))

    def make():
        rows = _rows(series)
        return count_protons(rows[rows["run"].isin(chosen["run"])], chosen, m, g)

    return _cached(key, make)


def rows_of(series: int) -> pd.DataFrame:
    """Events of one series in the runs that are switched on."""
    return _rows(series)


def monitor(series: int | None = None) -> pd.DataFrame:
    """Neutron monitor table without the runs that were switched off."""
    table = data().monitor
    if series is not None:
        table = table[table["series"] == series]
    off = runs_off()
    keep = [(int(s), int(r)) not in off
            for s, r in zip(table["series"], table["run"], strict=True)]
    return add_counts(table[np.array(keep, dtype=bool)], float(get("post_scale", 1.0)))


@dataclass
class Row:
    """Rate ratio of one series."""

    series: int
    name: str
    length: float
    trap_ms: float
    setting: float
    total: dict
    monitor: float
    monitor_sd: float
    ratio: dict[str, tuple[float, float]]
    problem: str
    runs: pd.DataFrame
    factor: float
    openings: int
    pairs: int
    table: pd.DataFrame


def _run_ratio(total: dict, table: pd.DataFrame, trap_ms: float, openings: float, clock: Timing):
    scale = float(get("post_scale", 1.0))
    n, sd = monitor_total(table, scale)
    proton_s, _ = clock.exposure(trap_ms, total["openings"])
    _, monitor_s = clock.exposure(trap_ms, openings)
    return n, sd, {
        key: rate_ratio(total[key], total[f"{key}_sd"], n, sd, proton_s, monitor_s)
        for key in COUNTING
    }


def result(m: str, series: int, each_run: bool = False) -> Row:
    """Protons, neutron monitor and rate ratio of one series.

    Only runs with a monitor file enter the ratio, and the protons are counted
    in the same runs. With each_run the ratio of every run is worked out too.
    """
    info = series_info().set_index("series").loc[series]
    runs = used_runs(series)
    table = monitor(series)
    have = set(table["run"])
    both = runs[runs["run"].isin(have)]
    problem = ""
    if not np.isfinite(info["trap_ms"]) or info["trap_ms"] <= 0:
        problem = "Trapping time is missing"
    elif runs.empty:
        problem = "All runs are switched off"
    elif both.empty:
        problem = "No neutron file"
    elif len(both) < len(runs):
        problem = f"{len(runs) - len(both)} run(s) left out, no neutron file"
    usable = not both.empty and np.isfinite(info["trap_ms"]) and info["trap_ms"] > 0
    counted = count(m, series, both if usable else runs)
    nan = {key: (np.nan, np.nan) for key in COUNTING}
    n = sd = np.nan
    ratio, rows = nan, []
    if usable:
        cycle = timing()
        openings = both.set_index("run")["openings"]
        monitored = table.groupby("run")["openings"].first()
        n, sd, ratio = _run_ratio(counted.total, table[table["run"].isin(both["run"])],
                                  info["trap_ms"], float(monitored[both["run"]].sum()), cycle)
        for total in counted.runs.to_dict("records") if each_run else ():
            part = table[table["run"] == total["run"]]
            a, b, each = _run_ratio(total, part, info["trap_ms"],
                                    float(monitored[total["run"]]), cycle)
            rows.append({"run": total["run"], "openings": openings[total["run"]],
                         "monitor": a, "monitor_sd": b,
                         **{f"{k}_ratio": v[0] for k, v in each.items()},
                         **{f"{k}_ratio_sd": v[1] for k, v in each.items()}})
    length, no_length = trap_length(info)
    factor_value, factor_sd, no_factor = ratio_factor(info)
    if factor_value != 1.0 or factor_sd:
        ratio = {
            k: (v * factor_value, float(np.hypot(e * factor_value, v * factor_sd)))
            for k, (v, e) in ratio.items()
        }
    problem = "; ".join(t for t in (problem, no_length, no_factor) if t)
    return Row(
        series=series,
        name=series_name(series),
        length=float(length),
        factor=factor_value,
        openings=int(runs["openings"].sum()),
        pairs=len(both),
        table=table[table["run"].isin(both["run"])] if usable else table,
        trap_ms=float(info["trap_ms"]),
        setting=float(info["setting"]),
        total=counted.total,
        monitor=n,
        monitor_sd=sd,
        ratio=ratio,
        problem=problem,
        runs=pd.DataFrame(rows),
    )


def results(m: str) -> list[Row]:
    table = series_info()
    if m not in methods():
        return []
    return [result(m, int(s)) for s in table.loc[table["use"], "series"]]


def fit(rows: list[Row], how: str) -> tuple[Lifetime | None, list[Row], str]:
    """Lifetime from the usable series, or the reason why there is none."""
    good = [r for r in rows if np.isfinite(r.ratio[how][0]) and np.isfinite(r.length)
            and r.length > 0]
    if len({r.length for r in good}) < 2:
        return None, good, "The fit needs at least two different trap lengths."
    try:
        found = neutron_lifetime(
            [r.length for r in good],
            [r.ratio[how][0] for r in good],
            [r.ratio[how][1] for r in good],
            deposit(),
        )
    except ValueError as error:
        return None, good, str(error)
    return found, good, ""


def headline() -> tuple[str, list[tuple[str, str, str, str]]]:
    """The text and the four large numbers at the top of every page.

    They come from the same functions as the pages, so each choice changes them
    at once.
    """
    if data() is None:
        return "From the waveform files to the neutron lifetime", []
    series, m, how = active_series(), method(), counting()
    cards, name = [], series_name(series)
    line = name + (f"<br>{METHOD_NAMES[m]}, {energy_unit().short} and {time_unit().short}"
                   if has_protons() else "<br>Neutron files only")

    def pm(value, sd, digits=0):
        return f"{value:,.{digits}f} ± {sd:,.{digits}f}" if np.isfinite(value) else "not available"

    try:
        if has_protons():
            total = count(m, series).total
            for key, text, color in (("poisson", "Protons, timing spectrum", "#1239b5"),
                                     ("direct", "Protons, direct count", "#c2570c")):
                used = "in use for the lifetime" if key == how else f"series {series}"
                cards.append((text, pm(total[key], total[f"{key}_sd"]), used, color))
        if has_neutrons():
            table = monitor(series)
            if len(table):
                cards.append(("Neutrons, alphas + tritons",
                              pm(*monitor_total(table, float(get("post_scale", 1.0)))),
                              f"{table['run'].nunique()} runs of series {series}", "#008a5e"))
        if has_protons() and has_neutrons():
            life, used, why = fit(results(m), how)
            cards.append(("Neutron lifetime", pm(life.seconds, life.sd, 1) + " s" if life
                          else "not available",
                          f"{len(used)} series" if life else why, "#c0161d"))
    except ValueError as error:
        return f"{line}<br>{error}", []
    return line, cards


def corrected(life: Lifetime) -> tuple[float, float, float]:
    """Lifetime with the typed corrections, its statistical and systematic error."""
    table = get("corrections")
    if table is None:
        return life.seconds, life.counting_sd, life.monitor_sd
    rows = table[table["use"].fillna(False).astype(bool)]
    shift = pd.to_numeric(rows["seconds"], errors="coerce").fillna(0.0)
    sd = pd.to_numeric(rows["sd"], errors="coerce").fillna(0.0)
    return (life.seconds + float(shift.sum()), life.counting_sd,
            float(np.sqrt(life.monitor_sd**2 + (sd**2).sum())))


def runs_table() -> pd.DataFrame:
    """One row per run: files, counts of every method, neutrons and rate ratios."""
    d, off = data(), runs_off()
    out = pd.DataFrame({
        "series": d.runs["series"], "proton_file": d.runs["file"],
        "proton_file_mb": (d.runs["records"] * RECORD_BYTES / 1e6).where(d.runs["file"] != ""),
        "events": d.runs["records"], "run": d.runs["run"], "openings": d.runs["openings"],
        "neutron_file": d.runs["neutron_file"],
        "neutron_file_mb": (d.runs["neutron_openings"] * 4 * MONITOR_CHANNELS / 1e6).where(
            d.runs["neutron_file"] != ""),
        "neutron_openings": d.runs["neutron_openings"]})
    out["used"] = [(int(a), int(b)) not in off
                   for a, b in zip(out["series"], out["run"], strict=True)]
    keys = ["series", "run"]
    table = monitor()
    if len(table):
        sums = table.groupby(keys)[["c1", "c2", "c3", "c4", "alpha", "triton", "monitor"]].sum()
        sums["monitor_sd"] = table.groupby(keys)["monitor_sd"].agg(
            lambda v: float(np.sqrt((v**2).sum())))
        names = {"alpha": "alphas", "triton": "tritons", "monitor": "alpha_plus_triton",
                 "monitor_sd": "alpha_plus_triton_sd"}
        out = out.merge(sums.rename(columns=names).reset_index(), on=keys, how="left")
    for m in methods():
        parts = []
        for number in series_info()["series"]:
            number = int(number)
            part = count(m, number).runs.drop(columns=["events", "openings", "series"],
                                              errors="ignore")
            each = result(m, number, each_run=True).runs
            if len(each):
                part = part.merge(each.drop(columns=["openings", "monitor", "monitor_sd"]),
                                  on="run", how="left")
            parts.append(part.assign(series=number))
        joined = pd.concat(parts, ignore_index=True)
        out = out.merge(joined.rename(columns={c: f"{m}_{c}" for c in joined if c not in keys}),
                        on=keys, how="left")
    return out


def neutron_table() -> pd.DataFrame:
    """Counts of every run and detector, first the file that they come from."""
    found = monitor()
    if found.empty:
        return found
    if not series_info()["trap_ms"].isna().all():
        trap_ms = series_info().set_index("series")["trap_ms"]
        seconds = np.array([
            timing().exposure(trap_ms.get(a, np.nan), b)[1]
            for a, b in zip(found["series"], found["openings"], strict=True)], dtype=float)
        found["rate"] = found["monitor"] / seconds
        found["rate_sd"] = found["monitor_sd"] / seconds
    names = data().runs[["series", "run", "neutron_file", "neutron_openings"]]
    found = found.merge(names, on=["series", "run"], how="left")
    found["neutron_file_mb"] = found.pop("neutron_openings") * 4 * MONITOR_CHANNELS / 1e6
    first = ["series", "neutron_file", "neutron_file_mb"]
    return found[[*first, *(c for c in found if c not in first)]]


def lifetime_table() -> pd.DataFrame:
    """Lifetime for each method and each way of counting."""
    rows = []
    for m in methods():
        found = results(m)
        for how in COUNTING:
            life, used, _ = fit(found, how)
            rows.append(
                {
                    "method": m,
                    "counting": how,
                    "lifetime": life.seconds if life else np.nan,
                    "lifetime_sd": life.sd if life else np.nan,
                    "slope": life.line.slope if life else np.nan,
                    "slope_sd": life.line.slope_sd if life else np.nan,
                    "intercept": life.line.intercept if life else np.nan,
                    "chi2": life.line.chi2 if life else np.nan,
                    "dof": life.line.dof if life else 0,
                    "series": len(used),
                }
            )
    return pd.DataFrame(rows)


def results_table(m: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "series": r.series,
                "length_cm": r.length,
                "factor": r.factor,
                "trap_ms": r.trap_ms,
                "setting": r.setting,
                "openings": r.total["openings"],
                "signal": r.total["signal"],
                "background": r.total["background"],
                "net": r.total["net"],
                "poisson": r.total["poisson"],
                "poisson_sd": r.total["poisson_sd"],
                "direct": r.total["direct"],
                "direct_sd": r.total["direct_sd"],
                "monitor": r.monitor,
                "monitor_sd": r.monitor_sd,
                "poisson_ratio": r.ratio["poisson"][0],
                "poisson_ratio_sd": r.ratio["poisson"][1],
                "direct_ratio": r.ratio["direct"][0],
                "direct_ratio_sd": r.ratio["direct"][1],
                "note": r.problem,
            }
            for r in results(m)
        ]
    )


# --- Summary and saving -----------------------------------------------------


def summary() -> pd.DataFrame:
    """One row for each series: files, trap, windows, protons, neutrons, ratio.

    The method is the one that is chosen on the left. The Igor version has the
    same table with the same column names.
    """
    d, m, rows = data(), method(), []
    unit = factor(m) if has_protons() else np.nan
    # A series that is switched off for the fit keeps its numbers in the table.
    found = {int(n): result(m, int(n)) for n in series_info()["series"]} if has_protons() else {}
    for info in series_info().to_dict("records"):
        series = int(info["series"])
        runs = d.runs[d.runs["series"] == series]
        records, waves = int(runs["records"].sum()), int(runs["neutron_openings"].sum())
        table, r = monitor(series), found.get(series)
        both = used_runs(series)
        if len(table):
            both = both[both["run"].isin(set(table["run"]))]
        cycle = timing()
        proton_s, _ = cycle.exposure(info["trap_ms"], float(both["openings"].sum()))
        _, neutron_s = cycle.exposure(info["trap_ms"], float(both["neutron_openings"].sum()))
        length, problem = trap_length(info)
        neutrons, neutrons_sd = (monitor_total(table, float(get("post_scale", 1.0)))
                                 if len(table) else (np.nan, np.nan))
        row = {
            "series": series,
            "proton_files": int((runs["file"] != "").sum()),
            "proton_files_mb": records * RECORD_BYTES / 1e6,
            "events": records,
            "neutron_files": int((runs["neutron_file"] != "").sum()),
            "neutron_files_mb": waves * 4 * MONITOR_CHANNELS / 1e6,
            "use": bool(info["use"]),
            "runs_counted": len(both),
            "openings": int(both["openings"].sum()),
            "grounded_electrodes": info["electrodes"],
            "trap_length_cm": length,
            "trap_time_ms": info["trap_ms"],
            "total_trap_time_s": proton_s,
            "neutron_time_s": neutron_s,
            "method": METHOD_NAMES[m] if r is not None else "neutrons only",
        }
        if r is not None:
            g, top, t = gates(m, series), peak(m, series), r.total
            row |= {
                "signal_from_us": time_us(g.signal[0]), "signal_to_us": time_us(g.signal[1]),
                "background_from_us": time_us(g.background[0]),
                "background_to_us": time_us(g.background[1]),
                "both_ends_count": g.include_stop,
                "energy_cut_low_kev": g.cut[0] * unit if g.cut else np.nan,
                "energy_cut_high_kev": g.cut[1] * unit if g.cut else np.nan,
                "signal_counts": t["signal"], "signal_counts_sd": np.sqrt(t["signal"]),
                "background_counts": t["background"],
                "background_counts_sd": np.sqrt(t["background"]),
                "protons_net": t["net"], "protons_net_sd": t["net_sd"],
                "protons_poisson": t["poisson"], "protons_poisson_sd": t["poisson_sd"],
                "protons_direct": t["direct"], "protons_direct_sd": t["direct_sd"],
                "protons_per_opening": t["per_opening"],
            }
        row |= {"alphas_tritons": neutrons, "alphas_tritons_sd": neutrons_sd}
        if r is not None:
            rate = (r.total["net"] / proton_s) / (neutrons / neutron_s) if (
                neutrons > 0 and proton_s > 0) else np.nan
            row |= {
                "ratio_net": rate,
                "ratio_net_sd": rate * float(np.hypot(
                    r.total["net_sd"] / r.total["net"], neutrons_sd / neutrons))
                if np.isfinite(rate) and r.total["net"] > 0 else np.nan,
                "ratio_poisson": r.ratio["poisson"][0], "ratio_poisson_sd": r.ratio["poisson"][1],
                "ratio_direct": r.ratio["direct"][0], "ratio_direct_sd": r.ratio["direct"][1],
                "peak_kev": top.center * unit if top else np.nan,
                "peak_kev_sd": top.center_sd * unit if top else np.nan,
                "peak_sigma_kev": top.sigma * unit if top else np.nan,
            }
        row["remark"] = r.problem if r is not None else problem
        rows.append(row)
    return pd.DataFrame(rows)


def series_summary() -> pd.DataFrame:
    """Everything about each series in one row, with every method."""
    cycle, scale = timing(), float(get("post_scale", 1.0))
    rows = []
    for info in series_info().to_dict("records"):
        series = int(info["series"])
        runs, table = used_runs(series), monitor(series)
        both = runs[runs["run"].isin(set(table["run"]))]
        length, _ = trap_length(info)
        factor_value, factor_sd, _ = ratio_factor(info)
        proton_s, _ = cycle.exposure(info["trap_ms"], float(both["openings"].sum()))
        _, neutron_s = cycle.exposure(info["trap_ms"], float(both["neutron_openings"].sum()))
        row = {
            "series": series,
            "used_in_fit": info["use"],
            "central_electrodes": info["electrodes"],
            "trapping_time_ms": info["trap_ms"],
            "trap": trap(),
            "first_central_electrode": first_electrode(info),
            "trap_length_cm": length,
            "tested_setting": info["setting"],
            "note": info["note"],
            "proton_files": int((runs["file"] != "").sum()),
            "neutron_files": int(table["run"].nunique()),
            "runs_with_both": len(both),
            "runs_switched_off": sum(1 for a, _ in runs_off() if a == series),
            "first_run": int(runs["run"].min()) if len(runs) else 0,
            "last_run": int(runs["run"].max()) if len(runs) else 0,
            "trap_openings": int(runs["openings"].sum()),
            "events": int(runs["records"].sum()),
            "proton_time_s": proton_s,
            "neutron_time_s": neutron_s,
            "ratio_factor": factor_value,
            "ratio_factor_sd": factor_sd,
        }
        if len(table):
            total, sd = monitor_total(table, scale)
            row |= {name: int(table[key].sum()) for name, key in (
                ("c1", "c1"), ("c2", "c2"), ("c3", "c3"), ("c4", "c4"),
                ("below_alphas", "pre_alpha"), ("alphas", "alpha"), ("tritons", "triton"),
                ("above_tritons", "post_triton"))}
            row |= {"alpha_plus_triton": total, "alpha_plus_triton_sd": sd,
                    "alpha_triton_ratio": row["alphas"] / max(row["tritons"], 1),
                    "neutron_runs_to_look_at": int(table.loc[table["review"], "run"].nunique())}
            for d, part in table.groupby("detector"):
                row[f"detector_{d}"] = monitor_total(part, scale)[0]
        for m in methods():
            try:
                g, found, r = gates(m, series), peak(m, series), result(m, series)
            except ValueError:
                continue
            t, unit = r.total, factor(m)
            row |= {
                f"{m}_signal_from_us": time_us(g.signal[0]),
                f"{m}_signal_to_us": time_us(g.signal[1]),
                f"{m}_background_from_us": time_us(g.background[0]),
                f"{m}_background_to_us": time_us(g.background[1]),
                f"{m}_peak_kev": found.center * unit if found else np.nan,
                f"{m}_peak_fwhm_kev": found.fwhm * unit if found else np.nan,
                f"{m}_signal": t["signal"], f"{m}_background": t["background"],
                f"{m}_net": t["net"], f"{m}_net_sd": t["net_sd"],
                f"{m}_poisson": t["poisson"], f"{m}_poisson_sd": t["poisson_sd"],
                f"{m}_direct": t["direct"], f"{m}_direct_sd": t["direct_sd"],
                f"{m}_not_found": t["not_found"],
            }
            for how in COUNTING:
                row[f"{m}_{how}_ratio"], row[f"{m}_{how}_ratio_sd"] = r.ratio[how]
        rows.append(row)
    return pd.DataFrame(rows)


def time_us(sample: float) -> float:
    d = data().settings.digitizer
    return (sample - d.trigger_sample) * d.sample_us


def event_table(series: list[int] | None = None) -> pd.DataFrame:
    """The full event table with energies in keV, windows and proton numbers."""
    d = data()
    chosen = [int(v) for v in series_info()["series"]] if series is None else series
    events = d.events[d.events["series"].isin(chosen)]
    marks = {}
    for m in methods():
        for number in chosen:
            try:
                marks[m, number] = gates(m, number)
            except ValueError:
                pass  # the windows are wrong, so the event gets no mark
    return tables.event_table(events, d.runs, d.settings, marks, {m: factor(m) for m in methods()})


def default_save_folder() -> str:
    return str(Path.home() / "BL2_analysis")


def save_everything(folder: str | Path, formats: list[str], new_folder: bool = True) -> str:
    """Write the analysis, the series summary and the chosen event tables."""
    d = data()
    numbers = [int(v) for v in series_info()["series"]]
    folder = Path(folder).expanduser()
    if new_folder:
        name = f"series_{numbers[0]}" + (f"_to_{numbers[-1]}" if len(numbers) > 1 else "")
        folder = folder / f"{name}_{clock.strftime('%Y-%m-%d_%H%M%S')}"
    kept = {"events": d.events, "runs": d.runs, "series": series_info(), "monitor": d.monitor}
    if d.source:
        kept["truth"] = pd.DataFrame([d.source])
    if d.left_out is not None and len(d.left_out):
        kept["left_out"] = d.left_out
    where = save_analysis(folder, kept, d.settings)
    save_summary(where)
    # Every series has tables of its own. The summary has one row for each series.
    by_run, neutrons = runs_table(), neutron_table()
    for number in numbers:
        by_run[by_run["series"] == number].to_csv(where / f"runs_{number}.csv", index=False)
        if len(neutrons) and (neutrons["series"] == number).any():
            neutrons[neutrons["series"] == number].to_csv(
                where / f"neutrons_{number}.csv", index=False)
    if has_protons():
        for kind in formats:
            _, write, _ = tables.WRITERS[kind]
            for number in numbers:
                table = event_table([number])
                if kind == "itx":
                    content = write(table, f"s{number}_", tables.EVENT_COLUMNS)
                else:
                    content = write(table)
                (where / f"events_{number}.{kind}").write_bytes(content)
    return str(where)


def save_summary(folder: str | Path) -> None:
    """Update the parts of a saved analysis that depend on what is typed in."""
    folder = Path(folder)
    series_info().to_csv(folder / "series.csv", index=False)
    summary().to_csv(folder / "summary.csv", index=False)
    series_summary().to_csv(folder / "series_summary.csv", index=False)
    (folder / "choices.json").write_text(choices(), encoding="utf-8")


# Every choice that changes a number or the look of a plot.
CHOICES = (
    *TRAP_CHOICES, "method", "counting", "series", "energy_unit", "time_unit", "include_stop",
    "bands:lowest", "bands:number", "gain", "post_scale", "proton_extra", "monitor_extra",
    "deposit", "density", "density_sd", "solid", "solid_sd", "log_counts", "time_bin",
    "color_map", "map_range", "map_style", "test:x", "test:y", "test:name",
)
CHOICE_GROUPS = ("windows:", "early:", "cut:", "bands:", "scale:", "bin:", "recipe:", "recipe_on:")
CHOICE_TABLES = ("lengths", "corrections")


def choices(whole: bool = True) -> str:
    """The choices as text. With whole = False without the parts of one data set."""
    out = {k: v for k, v in store().items() if v is not None and (
        k in CHOICES or k.startswith(CHOICE_GROUPS))}
    if not whole:
        out.pop("series", None)
    tables = {k: get(k).to_dict("list") for k in CHOICE_TABLES if get(k) is not None}
    tables.setdefault("lengths", length_table().to_dict("list"))
    out["end_rule"] = 1
    if whole:
        out["runs_off"] = sorted([int(a), int(b)] for a, b in runs_off())
    return json.dumps({**out, **tables}, indent=2, default=_plain)


def _plain(value):
    """Numbers of numpy as ordinary numbers."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, set | np.ndarray):
        return list(value)
    raise TypeError(f"{type(value).__name__} cannot be saved")


def use_choices(text: str) -> None:
    """Bring back choices that were saved with choices()."""
    saved = json.loads(text)
    if not isinstance(saved, dict):
        raise ValueError("This is not a file with choices.")
    if "end_rule" not in saved:
        # Versions up to 2.2 left out the last sample of each window. The standard analysis
        # and the comparison tables count it.
        saved["include_stop"] = True
    for name, value in saved.items():
        if name in CHOICE_TABLES:
            put(name, pd.DataFrame(value))
        elif name.startswith("windows:") and value:
            put(name, tuple(tuple(w) for w in value))
        elif name.startswith("early:") and value:
            put(name, tuple(value))
        elif name == "runs_off" and data() is not None:
            known = set(zip(data().runs["series"], data().runs["run"], strict=True))
            st.session_state["runs_off"] = {(a, b) for a, b in value if (a, b) in known}
        elif name in CHOICES or name.startswith(CHOICE_GROUPS):
            put(name, value)
    if data() is not None:
        numbers = [int(v) for v in series_info()["series"]]
        if get("series") not in numbers:
            put("series", numbers[-1])
    for key in ("lengths_version", "corrections_version"):
        st.session_state[key] = st.session_state.get(key, 0) + 1
    st.session_state.pop("corrections_editor", None)
