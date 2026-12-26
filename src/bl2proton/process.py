"""Run the extraction over whole files and keep the results on disk."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .extraction import extract
from .io import NEUTRON_TYPE, PROTON_TYPE, DataError, open_waveforms, pair_runs
from .monitor import read_monitor
from .settings import GAUSS, METHODS, SAMPLES, SPEC, TRAP, Settings

CHUNK = 128


def holds_every_opening(kind: int) -> bool:
    """The _5 files have a record for each trap opening. The others may not."""
    return kind == 5


def extract_files(
    files: pd.DataFrame,
    settings: Settings,
    methods: tuple[str, ...] = METHODS,
    limit: int | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    every_opening: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract energy and time from every event in a list of waveform files.

    Returns one table with a row per event and one with a row per run. Leave
    out the Gaussian fit when time matters, since it is the slowest method.
    With a limit only the first events of each file are read, which is useful
    for trying out settings but not for counting.
    """
    settings.check()
    files = files.sort_values(["series", "run"], ignore_index=True)
    if files.empty:
        raise ValueError("Choose at least one waveform file.")
    if files["type"].nunique() > 1 or files.duplicated(["series", "run"]).any():
        raise ValueError("Choose one waveform file for each run, all of the same type.")
    kind = int(files["type"].iloc[0])
    whole = holds_every_opening(kind) if every_opening is None else every_opening
    total = int(sum(min(n, limit) if limit else n for n in files["records"]))
    finished = 0
    parts, runs = [], []
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        for item in files.itertuples():
            data = open_waveforms(item.path)
            count = min(len(data), limit) if limit else len(data)
            openings = len(data) if whole else settings.digitizer.openings_per_run
            if len(data) > openings:
                raise ValueError(
                    f"{item.file} has {len(data)} records but a run has {openings} openings."
                )
            starts = range(0, count, CHUNK)

            def work(start, data=data, count=count):
                piece = data[start : min(start + CHUNK, count)]
                return extract(
                    np.asarray(piece["spec"]), np.asarray(piece["preamp"]), settings, methods
                )

            for start, result in zip(starts, pool.map(work, starts), strict=True):
                size = len(result["spec_rail"])
                result = {
                    "series": np.full(size, item.series, dtype=np.int32),
                    "run": np.full(size, item.run, dtype=np.int32),
                    "row": np.arange(start, start + size, dtype=np.int32),
                    "stamp": np.asarray(data["spec_stamp"][start : start + size]),
                    "preamp_stamp": np.asarray(data["preamp_stamp"][start : start + size]),
                    **result,
                }
                parts.append(pd.DataFrame(result))
                finished += size
                if progress:
                    progress(finished, total, item.file)
            runs.append(
                {
                    "series": item.series,
                    "run": item.run,
                    "type": item.type,
                    "records": count,
                    "openings": openings,
                    "partial": count < len(data),
                    "file": item.file,
                    "path": item.path,
                }
            )
    events = (
        pd.concat(parts, ignore_index=True) if parts else empty_events(methods, settings)
    )
    return events, pd.DataFrame(runs)


def empty_events(methods: tuple[str, ...], settings: Settings) -> pd.DataFrame:
    """An event table without rows, but with all its columns."""
    blank = np.zeros((1, SAMPLES))
    blank[0, SAMPLES // 2] = 1.0
    row = {"series": [0], "run": [0], "row": [0], "stamp": [0.0], "preamp_stamp": [0.0],
           **extract(blank, blank, settings, methods)}
    return pd.DataFrame(row).iloc[:0]


def methods_in(events: pd.DataFrame) -> tuple[str, ...]:
    """Extraction methods that an event table holds."""
    return tuple(m for m in METHODS if f"{m}_energy" in events)


def methods_to_repeat(old: Settings, new: Settings) -> tuple[str, ...]:
    """Methods whose results change with the new settings.

    The Gaussian fit starts from the spec amp maximum, so it follows that too.
    The digitizer values only turn samples and counts into µs and volts.
    """
    spec = old.spec != new.spec
    changed = {SPEC: spec, GAUSS: spec or old.gauss != new.gauss, TRAP: old.trap != new.trap}
    return tuple(m for m in METHODS if changed[m])


def add_methods(
    events: pd.DataFrame,
    runs: pd.DataFrame,
    settings: Settings,
    methods: tuple[str, ...],
    progress: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    """Run methods on events that are already extracted. Old results are replaced."""
    files = runs.copy()
    more, _ = extract_files(files, settings, methods, progress=progress, every_opening=True)
    keys = ["series", "run", "row"]
    old = [c for c in more if c in events and c not in keys]
    kept = events.drop(columns=[c for c in events if c.split("_")[0] in methods
                                and c not in ("spec_rail",)])
    joined = kept.merge(more.drop(columns=[c for c in old if c in kept]), on=keys, how="left",
                        validate="one_to_one")
    if len(joined) != len(events):
        raise ValueError("The waveform files have changed since the first extraction.")
    return joined


def save_analysis(
    folder: str | Path, tables: dict[str, pd.DataFrame], settings: Settings, small: bool = False
) -> Path:
    """Write the extracted tables and the settings that produced them.

    The events go into one file for each series. With small their numbers are
    stored in single precision, which is still far better than the resolution
    of the detector.
    """
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if name != "events":
            table.to_csv(folder / f"{name}.csv", index=False)
            continue
        if small:
            wide = [c for c in table.select_dtypes("float64") if not c.endswith("stamp")]
            table = table.astype(dict.fromkeys(wide, "float32"))
        place = folder / "events"
        place.mkdir(exist_ok=True)
        for old in place.glob("series_*.parquet"):
            old.unlink()
        for series, part in table.groupby("series"):
            part.to_parquet(place / f"series_{series}.parquet", index=False, compression="zstd")
    (folder / "settings.yaml").write_text(settings.to_yaml(), encoding="utf-8")
    return folder


def load_analysis(folder: str | Path) -> tuple[dict[str, pd.DataFrame], Settings]:
    """Open a folder written by save_analysis."""
    folder = Path(folder).expanduser().resolve()
    needed = ["runs.csv", "series.csv", "settings.yaml"]
    missing = [name for name in needed if not (folder / name).exists()]
    if missing:
        raise ValueError(f"This is not a saved analysis. Missing: {', '.join(missing)}")
    parts = [pd.read_parquet(p) for p in sorted((folder / "events").glob("series_*.parquet"))]
    if parts:
        events = pd.concat(parts, ignore_index=True)
    elif (folder / "events.parquet").exists():  # saved by version 2.0
        events = pd.read_parquet(folder / "events.parquet")
    else:
        events = pd.DataFrame(columns=["series", "run", "row"])
    tables = {"events": events}
    for name in ("runs", "series", "monitor", "truth", "left_out"):
        path = folder / f"{name}.csv"
        if path.exists() and path.stat().st_size > 2:
            tables[name] = pd.read_csv(path)
    # The waveform files may have moved together with the saved analysis.
    runs = tables["runs"]
    for column in ("path", "neutron_path"):
        if column in runs:
            runs[column] = [str(_find(Path(p), folder)) if isinstance(p, str) else ""
                            for p in runs[column]]
    return tables, Settings.from_yaml((folder / "settings.yaml").read_text(encoding="utf-8"))


def _find(path: Path, folder: Path) -> Path:
    if not str(path) or str(path) == ".":
        return Path("")
    for place in (path, folder / path, folder.parent / path):
        if place.exists():
            return place
    return path


def with_waveforms(runs: pd.DataFrame) -> pd.DataFrame:
    """The runs whose waveform files are on this computer."""
    if "path" not in runs:
        return runs.iloc[:0]
    return runs[np.array([bool(p) and Path(p).is_file() for p in runs["path"]], dtype=bool)]


def _too_many_records(files, what, proton_type, neutron_type, whole, settings) -> dict:
    """Runs with more proton records than trap openings, and what is wrong with them."""
    found = {}
    if what == "neutron" or whole:
        return found
    openings = files[files["type"] == neutron_type].set_index(["series", "run"])["records"]
    for item in files[files["type"] == proton_type].itertuples():
        key = (int(item.series), int(item.run))
        if what == "both":
            most, text = int(openings[key]), "its neutron file has only {} openings"
        else:
            most, text = settings.digitizer.openings_per_run, "a run has {} openings"
        if item.records > most:
            found[key] = f"{item.file} has {item.records} records but {text.format(most)}."
    return found


READ = {"both": "Protons and neutrons", "proton": "Protons only", "neutron": "Neutrons only"}


def read_measurement(
    files: pd.DataFrame,
    settings: Settings,
    methods: tuple[str, ...] = METHODS,
    what: str = "both",
    proton_type: int = PROTON_TYPE,
    neutron_type: int = NEUTRON_TYPE,
    chosen: set[tuple[int, int]] | None = None,
    every_opening: bool | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    left_out: list[dict] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the chosen runs. Returns the events, the runs and the neutron counts.

    With what = "both" a run is read only when it has a proton file and a
    neutron file, so the lifetime always uses the same number of each.

    A damaged run stops the reading. With a list for left_out the run is left
    out instead, and the list gets its numbers and the reason. A file that
    cannot be reached always stops the reading.
    """
    if what not in READ:
        raise ValueError(f"Unknown choice {what}")
    pairs = pair_runs(files, proton_type, neutron_type)
    if chosen is not None:
        keep = [k in chosen for k in zip(pairs["series"], pairs["run"], strict=True)]
        pairs = pairs[keep]
    need = {"both": ["proton_file", "neutron_file"], "proton": ["proton_file"],
            "neutron": ["neutron_file"]}[what]
    pairs = pairs.dropna(subset=need)
    if pairs.empty:
        raise ValueError({
            "both": "None of the chosen runs has both a proton file and a neutron file.",
            "proton": "None of the chosen runs has a readable proton file.",
            "neutron": "None of the chosen runs has a readable neutron file.",
        }[what])
    keys = set(zip(pairs["series"], pairs["run"], strict=True))
    good = files[files["problem"] == ""]
    good = good[[k in keys for k in zip(good["series"], good["run"], strict=True)]]
    neutron = good[good["type"] == neutron_type] if what != "proton" else good.iloc[:0]
    whole = holds_every_opening(proton_type) if every_opening is None else every_opening
    damaged = _too_many_records(good, what, proton_type, neutron_type, whole, settings)
    monitor = read_monitor(neutron, neutron_type, damaged)
    if damaged:
        if left_out is None:
            raise DataError(next(iter(damaged.values())))
        left_out += [{"series": a, "run": b, "reason": damaged[a, b]} for a, b in sorted(damaged)]
        good, neutron = (t[[k not in damaged for k in zip(t["series"], t["run"], strict=True)]]
                         for t in (good, neutron))
        if good.empty:
            raise DataError("Every chosen run is damaged. " + left_out[0]["reason"])
    place = neutron.set_index(["series", "run"])
    if what == "neutron":
        events = empty_events(methods, settings)
        runs = neutron[["series", "run"]].copy()
        runs["type"], runs["records"], runs["partial"] = proton_type, 0, False
        runs["openings"], runs["file"], runs["path"] = neutron["records"], "", ""
        runs = runs.reset_index(drop=True)
    else:
        events, runs = extract_files(
            good[good["type"] == proton_type], settings, methods, progress=progress,
            every_opening=every_opening)
    lookup = list(zip(runs["series"], runs["run"], strict=True))
    has = [k in place.index for k in lookup]
    for name, column in (("neutron_file", "file"), ("neutron_path", "path")):
        runs[name] = [place.at[k, column] if h else "" for k, h in zip(lookup, has, strict=True)]
    runs["neutron_openings"] = [
        int(place.at[k, "records"]) if h else 0 for k, h in zip(lookup, has, strict=True)]
    # The neutron file knows how many times the trap was opened.
    if not whole and what == "both":
        runs["openings"] = runs["neutron_openings"]
    return events, runs, monitor
