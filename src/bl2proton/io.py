"""Find and read the binary files written by the BL2 data acquisition.

A name such as s_0900_r_000017_1.dat holds the series, the run and the file type.

_1  proton waveforms that passed the DAQ threshold
_4  pressures, high voltage and cryogen levels
_5  proton waveforms of every trap opening
_6  running counts of the neutron monitor
_7  DAQ gate trace
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd

from .places import is_cloud
from .settings import SAMPLES

# One trap opening: time stamp, spec amp waveform, time stamp, preamp waveform.
RECORD = np.dtype(
    [
        ("spec_stamp", "<f8"),
        ("spec", "<i2", (SAMPLES,)),
        ("preamp_stamp", "<f8"),
        ("preamp", "<i2", (SAMPLES,)),
    ]
)
RECORD_BYTES = RECORD.itemsize  # 8208
MONITOR_CHANNELS = 22

FILE_TYPES = {
    1: "Proton waveforms above threshold",
    4: "System monitoring",
    5: "Proton waveforms, every opening",
    6: "Neutron monitor counts",
    7: "DAQ gate trace",
}
PROTON_TYPE = 1  # used for the daily analysis
NEUTRON_TYPE = 6
_NAME = re.compile(r"^s_(\d+)_r_(\d+)_(\d+)\.dat$", re.IGNORECASE)


class DataError(ValueError):
    """A file does not have the layout its name promises."""


class LostFile(OSError):
    """A file could not be read to its end."""


# Seconds to wait before each new attempt, for files that come from the internet.
WAITS = (1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5)


def read_block(path: str | Path, start: int = 0, size: int | None = None,
               patient: bool = True) -> bytes:
    """Read a part of a file and check that all of it has arrived.

    A file on Google Drive can come late, so it is tried again for about 45 s.
    With patient = False it is tried for 3 s, which is enough for one plot.
    """
    path = Path(path)
    waits = (WAITS if patient else WAITS[:2]) if is_cloud(path) else ()
    for wait in (*waits, None):
        try:
            with open(path, "rb") as file:
                wanted = path.stat().st_size - start if size is None else size
                file.seek(start)
                data = file.read(wanted)
            if len(data) == wanted:
                return data
        except OSError:
            pass
        if wait is not None:
            time.sleep(wait)
    text = f"{path.name} could not be read to its end."
    if is_cloud(path):
        text += (" It is on Google Drive. Check that Google Drive for desktop is running and that "
                 "the internet works, then try again.")
    else:
        text += " Check that its disk is connected, then try again."
    raise LostFile(text)


def clean_path(text: str | Path) -> Path:
    """Accept a path pasted from a file browser, a terminal or a file:// link."""
    value = str(text).strip()
    if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1].strip()
    if value.lower().startswith("file://"):
        value = unquote(urlparse(value).path)
    elif os.name != "nt":
        value = value.replace("\\ ", " ")
    if not value:
        raise ValueError("Enter the folder that holds the .dat files.")
    return Path(os.path.expandvars(value)).expanduser().resolve()


def parse_name(path: str | Path) -> tuple[int, int, int] | None:
    """Return (series, run, type) or None if this is not a BL2 file name."""
    match = _NAME.match(Path(path).name)
    return tuple(int(part) for part in match.groups()) if match else None


def _files_below(root: Path) -> list[Path]:
    """All files in a folder and in the folders inside it.

    Links are followed, because the shortcuts of Google Drive are links. A
    folder that was already searched is not searched again.
    """
    seen, found = set(), []
    for place, inside, names in os.walk(root, followlinks=True):
        real = os.path.realpath(place)
        if real in seen:
            inside.clear()
            continue
        seen.add(real)
        found += [Path(place) / name for name in names]
    return sorted(found)


def scan_folder(
    folder: str | Path, proton_type: int = PROTON_TYPE, neutron_type: int = NEUTRON_TYPE
) -> pd.DataFrame:
    """List every BL2 file below a folder with its size and record count.

    The two type numbers say which files hold proton waveforms and neutron
    counts. The other types are listed too. A _5 file always counts as a
    waveform file, because it has the same layout as a _1 file.
    """
    root = clean_path(folder)
    if not root.is_dir():
        raise ValueError(f"There is no folder at {root}")
    if proton_type == neutron_type:
        raise ValueError("The proton and neutron files need different types.")
    rows = []
    for path in _files_below(root):
        parts = parse_name(path)
        if parts is None:
            continue
        series, run, kind = parts
        try:
            size = path.stat().st_size
        except OSError:  # a link to a file that is gone
            continue
        records, problem = 0, ""
        if kind == neutron_type:
            records, rest = divmod(size, 4 * MONITOR_CHANNELS)
            if rest or records == 0:
                problem = "not a whole number of 22-channel records"
        elif kind in (proton_type, 1, 5):
            records, rest = divmod(size, RECORD_BYTES)
            if rest:
                problem = f"{rest} bytes left over after {records} records"
        rows.append(
            {
                "series": series,
                "run": run,
                "type": kind,
                "contents": FILE_TYPES.get(kind, "Not in the standard list"),
                "records": records,
                "megabytes": size / 1e6,
                "problem": problem,
                "file": path.name,
                "path": str(path),
            }
        )
    columns = [
        "series", "run", "type", "contents", "records", "megabytes", "problem", "file", "path",
    ]
    table = pd.DataFrame(rows, columns=columns)
    if len(table):
        repeated = table.duplicated(["series", "run", "type"], keep="first")
        table.loc[repeated, "problem"] = "second copy of the same run"
        table = table.sort_values(["series", "run", "type", "path"], ignore_index=True)
    return table


def pair_runs(
    files: pd.DataFrame, proton_type: int = PROTON_TYPE, neutron_type: int = NEUTRON_TYPE
) -> pd.DataFrame:
    """One row for each run, with its proton file and its neutron file."""
    good = files[files["problem"] == ""]
    parts = {}
    for name, kind in (("proton", proton_type), ("neutron", neutron_type)):
        part = good.loc[good["type"] == kind, ["series", "run", "records", "megabytes", "file"]]
        parts[name] = part.rename(
            columns={"records": f"{name}_records", "megabytes": f"{name}_mb",
                     "file": f"{name}_file"}
        )
    pairs = parts["proton"].merge(parts["neutron"], on=["series", "run"], how="outer")
    pairs["status"] = np.select(
        [pairs["proton_file"].notna() & pairs["neutron_file"].notna(),
         pairs["proton_file"].notna()],
        ["both files", "no neutron file"],
        "no proton file",
    )
    return pairs.sort_values(["series", "run"], ignore_index=True)


def choose_numbers(text: str, numbers) -> set[int]:
    """Read a choice such as "1-50, 60, 75-80". An empty text means all."""
    known = {int(n) for n in numbers}
    text = text.strip()
    if not text:
        return known
    chosen: set[int] = set()
    for part in re.split(r"[,;\s]+(?![-–])", re.sub(r"\s*[-–]\s*", "-", text)):
        if not part:
            continue
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not match:
            raise ValueError(f"'{part}' is not a run number or a range such as 1-50.")
        low = int(match.group(1))
        high = int(match.group(2) or low)
        if high < low:
            raise ValueError(f"The range {part} runs backward.")
        chosen |= {n for n in known if low <= n <= high}
    return chosen


def open_waveforms(path: str | Path, rows=None, patient: bool = True) -> np.ndarray:
    """Read the records of a _1 or _5 file. With rows only these records are read."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as error:
        raise LostFile(f"{path.name} cannot be found.") from error
    if size % RECORD_BYTES:
        raise DataError(f"{path.name} is not a whole number of {RECORD_BYTES}-byte records.")
    if size == 0:
        return np.empty(0, dtype=RECORD)
    if rows is None:
        return np.frombuffer(read_block(path, 0, size, patient), dtype=RECORD)
    rows = np.asarray(rows, dtype=int)
    if len(rows) and (rows.min() < 0 or (rows.max() + 1) * RECORD_BYTES > size):
        raise DataError(f"{path.name} has fewer records than before.")
    if len(rows) > 0.2 * size / RECORD_BYTES:
        return np.frombuffer(read_block(path, 0, size, patient), dtype=RECORD)[rows]
    parts = [read_block(path, int(k) * RECORD_BYTES, RECORD_BYTES, patient) for k in rows]
    return np.frombuffer(b"".join(parts), dtype=RECORD)


def _counters(path: str | Path, patient: bool = True) -> np.ndarray:
    """The 22 running counts of a _6 file, one row for each channel."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as error:
        raise LostFile(f"{path.name} cannot be found.") from error
    openings, rest = divmod(size, 4 * MONITOR_CHANNELS)
    if rest or openings == 0:
        raise DataError(f"{path.name} is not a whole number of 22-channel records.")
    data = np.frombuffer(read_block(path, 0, size, patient), dtype="<i4")
    return data.reshape(MONITOR_CHANNELS, openings)


def read_counters(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a _6 file and return the 22 final counts and the number of openings.

    The file stores all openings of channel 1, then all of channel 2 and so on.
    Each value is a running sum, so the last one is the total for the run.
    """
    counts = _counters(path)
    if np.any(np.diff(counts[:16].astype(np.int64), axis=1) < 0):
        raise DataError(f"A running count goes down in {Path(path).name}.")
    return np.asarray(counts[:, -1], dtype=np.int64), counts.shape[1]


def read_counter_history(path: str | Path, points: int = 200) -> pd.DataFrame:
    """Running counts of the 16 thresholds at evenly spaced trap openings."""
    counts = _counters(path, patient=False)
    openings = counts.shape[1]
    at = np.unique(np.linspace(0, openings - 1, min(points, openings) + 1).astype(int))
    table = {"opening": at + 1}
    for d in range(4):
        for k in range(4):
            table[f"d{d + 1}_c{k + 1}"] = np.asarray(counts[4 * d + k, at], dtype=np.int64)
    return pd.DataFrame(table)


def read_system_file(path: str | Path) -> pd.DataFrame:
    """Read a _4 file: a 4-byte Unix time and ten 8-byte readings per record."""
    path = Path(path)
    layout = np.dtype([("time", "<i4"), ("reading", "<f8", (10,))])
    if path.stat().st_size % layout.itemsize:
        raise DataError(f"{path.name} is not a whole number of {layout.itemsize}-byte records.")
    data = np.frombuffer(read_block(path, patient=False), dtype=layout)
    table = pd.DataFrame(data["reading"], columns=[f"reading_{i}" for i in range(1, 11)])
    table.insert(0, "time_utc", pd.to_datetime(data["time"], unit="s", utc=True))
    return table
