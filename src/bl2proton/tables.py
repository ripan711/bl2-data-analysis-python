"""Tables for the screen, for spreadsheets and for Igor Pro."""

from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from .counting import Gates, select
from .io import RECORD_BYTES
from .settings import GAUSS, METHOD_NAMES, SPEC, TRAP, Settings

PREAMP_RANGE_V = 0.2  # range of digitizer channel 2

# name: (unit, meaning). The order is the order in the exported files.
EVENT_COLUMNS: dict[str, tuple[str, str]] = {
    "series": ("", "Series number"),
    "proton_file": ("", "Name of the proton file"),
    "proton_file_mb": ("MB", "Size of that file, 1 MB = 10⁶ bytes"),
    "events_in_file": ("", "Number of events in that file"),
    "run": ("", "Run number"),
    "row": ("", "Position of the event in its file, from 0"),
    "opening": ("", "Trap opening, from 1. Only for files with every opening"),
    "stamp": ("", "Time stamp of the spec amp waveform, as written by the DAQ"),
    "preamp_stamp": ("", "Time stamp of the preamp waveform"),
    "spec_rail": ("", "Spec amp waveform reaches the end of the digitizer range"),
    "preamp_rail": ("", "Preamp waveform reaches the end of the digitizer range"),
    "spec_energy": ("a.u.", "Maximum minus the average without the peak"),
    "spec_energy_v": ("V", "The same height in volts"),
    "spec_energy_kev": ("keV", "Proton energy"),
    "spec_time": ("sample", "Sample of the maximum, from 0"),
    "spec_time_us": ("us", "Arrival time after the trigger"),
    "spec_window": ("", "Time window: signal, background, both (shared sample) or none"),
    "spec_protons": ("", "Proton band of the energy, 0 when outside all bands"),
    "spec_peak": ("a.u.", "Largest sample before background subtraction"),
    "spec_baseline": ("a.u.", "Average of the samples away from the peak"),
    "spec_noise": ("a.u.", "RMS of these samples about their average"),
    "spec_snr": ("", "Energy divided by the noise"),
    "spec_fwhm": ("sample", "Full width of the pulse at half height"),
    "spec_edge": ("", "Maximum lies at the edge of the search range"),
    "gauss_energy": ("a.u.", "Height A of the fitted Gaussian"),
    "gauss_energy_sd": ("a.u.", "Its uncertainty"),
    "gauss_energy_v": ("V", "The same height in volts"),
    "gauss_energy_kev": ("keV", "Proton energy"),
    "gauss_time": ("sample", "Center x0 of the fitted Gaussian"),
    "gauss_time_sd": ("sample", "Its uncertainty"),
    "gauss_time_us": ("us", "Arrival time after the trigger"),
    "gauss_window": ("", "Time window: signal, background, both (shared sample) or none"),
    "gauss_protons": ("", "Proton band of the energy, 0 when outside all bands"),
    "gauss_width": ("sample", "Width w, equal to the square root of 2 times sigma"),
    "gauss_width_sd": ("sample", "Its uncertainty"),
    "gauss_fwhm": ("sample", "Full width at half maximum"),
    "gauss_area": ("a.u. sample", "Area under the Gaussian"),
    "gauss_baseline": ("a.u.", "Baseline y0 of the fit"),
    "gauss_baseline_sd": ("a.u.", "Its uncertainty"),
    "gauss_rmse": ("a.u.", "RMS distance between the samples and the fit"),
    "gauss_r2": ("", "Coefficient of determination of the fit"),
    "gauss_chi2_dof": ("", "Chi squared per degree of freedom, with the spec amp noise"),
    "gauss_cov_y0_a": ("a.u.^2", "Covariance of y0 and A"),
    "gauss_cov_y0_x0": ("a.u. sample", "Covariance of y0 and x0"),
    "gauss_cov_y0_w": ("a.u. sample", "Covariance of y0 and w"),
    "gauss_cov_a_x0": ("a.u. sample", "Covariance of A and x0"),
    "gauss_cov_a_w": ("a.u. sample", "Covariance of A and w"),
    "gauss_cov_x0_w": ("sample^2", "Covariance of x0 and w"),
    "gauss_steps": ("", "Steps that the fit needed"),
    "gauss_ok": ("", "The fit converged to a peak inside the waveform"),
    "trap_energy": ("a.u.", "Energy filter halfway between its two crossings"),
    "trap_energy_v": ("V", "The same height in volts of the preamp channel"),
    "trap_energy_kev": ("keV", "Proton energy"),
    "trap_time": ("sample", "Start of the preamp step, or the filter maximum if chosen"),
    "trap_time_us": ("us", "Arrival time after the trigger"),
    "trap_window": ("", "Time window: signal, background, both (shared sample) or none"),
    "trap_protons": ("", "Proton band of the energy, 0 when outside all bands"),
    "trap_time_maximum": ("sample", "Maximum of the time filter"),
    "trap_time_height": ("a.u.", "Height of the time filter"),
    "trap_maximum": ("a.u.", "Largest value of the energy filter"),
    "trap_maximum_sample": ("sample", "Where the energy filter is largest"),
    "trap_level": ("a.u.", "Crossing level, 70 % of the maximum in the standard settings"),
    "trap_first": ("sample", "Crossing before the maximum"),
    "trap_last": ("sample", "Crossing after the maximum"),
    "trap_first_exact": ("sample", "First crossing between two samples"),
    "trap_last_exact": ("sample", "Second crossing between two samples"),
    "trap_middle": ("sample", "Point where the energy is read"),
    "trap_complete": ("", "Both crossings lie inside the waveform"),
    "trap_baseline": ("a.u.", "Average of the preamp waveform before the pulse"),
    "trap_noise": ("a.u.", "RMS of the preamp waveform in the baseline range"),
    "trap_filter_noise": ("a.u.", "RMS of the energy filter in the baseline range"),
    "trap_snr": ("", "Energy divided by the noise of the energy filter"),
    "trap_drift": ("a.u./sample", "Slope of the preamp baseline"),
    "trap_rising": ("", "Slope of the rising leg, 1 for a clean pulse"),
    "trap_falling": ("", "Slope of the falling leg, -1 for a clean pulse"),
    "trap_flat": ("", "Slope of the flat top, 0 for a clean pulse"),
    "trap_undershoot": ("a.u.", "Lowest value of the energy filter after the pulse"),
    "trap_pulses": ("", "Separate steps seen by the time filter"),
    "trap_gap": ("sample", "Time between the first two separate steps"),
}
MARKS = ("window", "protons")


def event_table(
    events: pd.DataFrame,
    runs: pd.DataFrame,
    settings: Settings,
    gates: dict[tuple[str, int], Gates],
    factors: dict[str, float],
) -> pd.DataFrame:
    """Everything known about each event, in one flat table.

    gates holds the windows and bands for each method and series, and factors
    the energy in keV for one digitizer count of each method.
    """
    out = events.copy()
    info = runs[["series", "run", "type"]].assign(
        proton_file=runs["file"], events_in_file=runs["records"],
        proton_file_mb=runs["records"] * RECORD_BYTES / 1e6)
    out = out.merge(info, on=["series", "run"], how="left")
    out["opening"] = np.where(out["type"] == 5, out["row"] + 1, np.nan)
    volts = settings.digitizer.spec_range_v / 65536
    scale = {SPEC: volts, GAUSS: volts, TRAP: PREAMP_RANGE_V / 65536}
    for m, factor in factors.items():
        if f"{m}_energy" not in out:
            continue
        out[f"{m}_energy_v"] = out[f"{m}_energy"] * scale[m]
        out[f"{m}_energy_kev"] = out[f"{m}_energy"] * factor
        out[f"{m}_time_us"] = (
            out[f"{m}_time"] - settings.digitizer.trigger_sample
        ) * settings.digitizer.sample_us
        window = np.full(len(out), "none", dtype=object)
        protons = np.zeros(len(out), dtype=np.int8)
        for series in out["series"].unique():
            g = gates.get((m, int(series)))
            if g is None:
                continue
            here = (out["series"] == series).to_numpy()
            marks = select(out[here], m, g)
            window[here] = np.select(
                [marks["signal"] & marks["background"], marks["signal"], marks["background"]],
                ["both", "signal", "background"], "none"
            )
            protons[here] = marks["band"].to_numpy()
        out[f"{m}_window"] = window
        out[f"{m}_protons"] = protons
    ordered = [c for c in EVENT_COLUMNS if c in out]
    return out[ordered]


def columns_of(method: str, columns) -> list[str]:
    """The identification columns and those of one method."""
    others = [m for m in (SPEC, GAUSS, TRAP) if m != method]
    shared = ("spec_rail", "preamp_rail", "preamp_stamp")
    return [c for c in columns if c in shared or c.split("_")[0] not in others]


# --- Writers ----------------------------------------------------------------


def to_csv(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False, float_format="%.8g").encode("utf-8")


def to_tab(table: pd.DataFrame) -> bytes:
    """Tab-delimited text. Igor Pro reads it with Load Delimited Text."""
    plain = table.copy()
    for column in plain.select_dtypes("bool"):
        plain[column] = plain[column].astype(int)
    return plain.to_csv(index=False, sep="\t", na_rep="NaN", float_format="%.8g").encode("utf-8")


def wave_name(text: str, prefix: str = "") -> str:
    """A legal Igor wave name of at most 31 characters."""
    name = re.sub(r"\W", "_", f"{prefix}{text}", flags=re.ASCII)
    if not re.match(r"[A-Za-z]", name):
        name = f"w_{name}"
    return name[:31]


def to_igor(
    table: pd.DataFrame, prefix: str = "", notes: dict[str, tuple[str, str]] | None = None
) -> bytes:
    """Igor Text (.itx). Loading the file makes one wave for each column.

    Numbers become double precision waves and words become text waves. Units
    and descriptions go into the wave notes.
    """
    names: dict[str, str] = {}
    for column in table:
        name, count = wave_name(str(column), prefix), 1
        while name.lower() in {n.lower() for n in names.values()}:
            count += 1
            name = f"{wave_name(str(column), prefix)[:28]}_{count}"
        names[column] = name
    words = [c for c in table if not pd.api.types.is_numeric_dtype(table[c])]
    numbers = [c for c in table if c not in words]
    out = io.StringIO()
    out.write("IGOR\n")
    # A declaration line should stay short, so the waves come in groups.
    for start in range(0, len(numbers), 12):
        group = numbers[start : start + 12]
        block = table[group].astype(float)
        out.write("WAVES/D/O\t" + ", ".join(names[c] for c in group) + "\nBEGIN\n")
        text = block.to_csv(index=False, header=False, sep="\t", na_rep="NaN",
                            float_format="%.10g", lineterminator="\n")
        out.write("\t" + text[:-1].replace("\n", "\n\t") + "\n" if text else "")
        out.write("END\n")
    for column in words:
        out.write(f"WAVES/T/O\t{names[column]}\nBEGIN\n")
        clean = ["" if pd.isna(v) else str(v) for v in table[column]]
        out.writelines(
            '\t"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            .replace("\t", "\\t") + '"\n'
            for v in clean
        )
        out.write("END\n")
    for column, name in names.items():
        unit, meaning = (notes or {}).get(column, ("", ""))
        if meaning:
            text = meaning + (f" ({unit})" if unit else "")
            out.write(f'X Note/K {name}, "{text}"\n')
    out.write("\n")
    return out.getvalue().encode("utf-8")


WRITERS = {
    "csv": ("CSV", to_csv, "text/csv"),
    "txt": ("Tab-delimited text", to_tab, "text/plain"),
    "itx": ("Igor Pro text", to_igor, "text/plain"),
}


def column_guide() -> str:
    """docs/Tables.md lists the columns with this text."""
    groups = [("Every event", "")]
    groups += [(METHOD_NAMES[m], m) for m in (SPEC, GAUSS, TRAP)]
    general = [c for c in EVENT_COLUMNS if c.split("_")[0] not in (SPEC, GAUSS, TRAP)]
    general.insert(general.index("preamp_rail"), "spec_rail")
    lines = []
    for title, m in groups:
        names = general if not m else [
            c for c in EVENT_COLUMNS if c.split("_")[0] == m and c not in general]
        lines += [f"### {title}", "", "| Column | Unit | Meaning |", "| --- | --- | --- |"]
        lines += [f"| `{c}` | {EVENT_COLUMNS[c][0]} | {EVENT_COLUMNS[c][1]} |" for c in names]
        lines.append("")
    return "\n".join(lines)
