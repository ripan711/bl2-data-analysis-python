"""Every plot of the dashboard, built from the current choices.

The pages, the plot editor and the export all take their plots from the list
at the end of this file, so they always show the same thing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import state as s
import streamlit as st

from bl2proton import deep, editor, studies
from bl2proton import figures as F
from bl2proton.counting import spectrum
from bl2proton.io import read_counter_history
from bl2proton.lifetime import fit_line
from bl2proton.monitor import DETECTORS, ratio_trend
from bl2proton.process import with_waveforms
from bl2proton.settings import METHOD_NAMES, TRAP
from bl2proton.units import KEV, MICRO

CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def show(figure, key: str, name: str | None = None) -> None:
    """Draw a figure. The camera button saves it as a sharp PNG."""
    st.plotly_chart(
        figure, theme=None, key=f"fig:{key}", width="stretch",
        config={**CONFIG, "toImageButtonOptions": {
            "format": "png", "filename": name or key, "scale": 3}},
    )


def draw(name: str, otherwise: str = "", height: int | None = None) -> None:
    """Draw a plot from the list with a button that opens it in the editor."""
    figure = make(name)
    if figure is None:
        st.info(otherwise or "There are no data for this plot.")
        return
    if height:  # plots side by side look better with one height
        figure.update_layout(height=height, title_y=1 - 16 / height)
    show(figure, name)
    if st.button("Edit this plot", key=f"edit:{name}", icon=":material/edit:", type="tertiary"):
        s.put("editor:source", "program")
        s.put("editor:plot", name)
        st.switch_page("views/editor.py")


def recipe_name(name: str) -> str:
    """Changes belong to one choice of units, because ranges and areas use them."""
    return f"{name}:{s.get('energy_unit', KEV)}:{s.get('time_unit', MICRO)}"


def changes(name: str) -> dict:
    """Changes from the plot editor, if they are switched on for the other pages."""
    recipe = s.get(f"recipe:{recipe_name(name)}")
    return recipe if recipe and s.get(f"recipe_on:{recipe_name(name)}", True) else {}


def make(name: str, sized: bool = False):
    """Build a plot with the changes from the editor.

    The pages show it at the size of the screen. With sized it keeps the size
    in centimeters that was chosen in the editor.
    """
    figure, recipe = PLOTS[name].build(), changes(name)
    if figure is None or not recipe:
        return figure
    height = figure.layout.height
    try:
        figure = editor.apply(figure, recipe)
    except (ValueError, KeyError):
        return figure  # the changes no longer fit the plot
    if not sized:
        figure.update_layout(width=None, height=height, title_y=1 - 16 / (height or 500))
    return figure


# --- Bins and colors --------------------------------------------------------


def bin_defaults() -> dict[str, float]:
    """Bin width and axis ends for the energy unit on screen."""
    if s.get("energy_unit", KEV) == KEV:
        return {"width": 0.25, "wide": 200.0, "near": 100.0}
    return {"width": 80.0, "wide": 65000.0, "near": 32000.0}


def bins() -> dict[str, float]:
    unit = s.get("energy_unit", KEV)
    return {k: float(s.get(f"bin:{unit}:{k}", v)) for k, v in bin_defaults().items()}


def is_log() -> bool:
    return bool(s.get("log_counts", True))


def time_bins() -> int:
    return int(s.get("time_bin", 4))


def colors() -> str:
    return s.get("color_map", next(iter(F.COLOR_MAPS)))


def low_first(text: str) -> str:
    return text[0].lower() + text[1:]


def _here():
    """Method, series and its name."""
    series = s.active_series()
    return s.method(), series, s.series_name(series)


# --- Protons ----------------------------------------------------------------


def timing():
    m, series, name = _here()
    return F.timing_spectrum(s.count(m, series).marks, s.gates(m, series), s.time_unit(), m, name,
                             time_bins(), is_log())


def energy():
    m, series, name = _here()
    b = bins()
    return F.energy_spectrum(s.count(m, series).marks, s.gates(m, series), s.energy_unit(), m,
                             name, b["width"], b["wide"], s.peak(m, series), is_log())


def net():
    m, series, name = _here()
    b = bins()
    return F.net_spectrum(s.count(m, series).marks, s.gates(m, series), s.energy_unit(), m, name,
                          b["width"], b["near"], is_log())


def energy_time_map():
    """The map in the style that is chosen on the page."""
    return energy_time(s.get("map_style", "sides") == "sides")


def energy_time(sides: bool = True):
    m, series, name = _here()
    b = bins()
    top = b["wide"] if s.get("map_range", "near") == "wide" else b["near"]
    return F.energy_time_map(s.count(m, series).marks, s.gates(m, series), s.time_unit(),
                             s.energy_unit(), m, name, top / 220, top, 8, s.peak(m, series),
                             colors=colors(), sides=sides)


def surface():
    m, series, name = _here()
    near = bins()["near"]
    return F.energy_time_surface(s.count(m, series).marks, s.gates(m, series), s.time_unit(),
                                 s.energy_unit(), m, name, near / 65, 0.65 * near)


def proton_trap():
    """The electrodes of the trap for the series on screen."""
    number = s.active_series()
    info = s.series_info().set_index("series").loc[number]
    length, _ = s.trap_length(info)
    kind = s.trap()
    title = f"{kind} trap, drawn to scale along its axis" if kind in s.TRAPS else (
        "Proton trap, drawn to scale along its axis")
    return F.proton_trap(s.length_table(), title, s.series_name(number), info["electrodes"],
                         s.first_electrode(info), int(s.get("door", s.MARK_II.door)), length)


def by_length():
    """Net energy spectrum of every series, for the same number of neutrons."""
    m, unit, b = s.method(), s.energy_unit(), bins()
    edges = F.energy_bins(unit, b["width"], 0.6 * b["near"])
    items = []
    for r in sorted(s.results(m), key=lambda r: (np.nan_to_num(r.length), r.series)):
        if not r.monitor > 0:
            continue
        table = spectrum(s.count(m, r.series).marks, s.gates(m, r.series), edges, unit.scale)
        items.append((s.series_name(r.series, short=True), edges,
                      table["net"].to_numpy() * 1e5 / r.monitor))
    if not items:
        return None
    return F.spectra_by_length(items, unit.label, (0, 0.6 * b["near"]),
                               "Energy spectrum for each trap length", m)


def three_methods():
    _, series, name = _here()
    if len(s.methods()) < 2:
        return None
    return F.compare_spectra(
        {m: (s.count(m, series).marks, s.gates(m, series), s.peak(m, series))
         for m in s.methods()}, name)


def other_method() -> str | None:
    others = [k for k in s.methods() if k != s.method()]
    chosen = s.get("other")
    return chosen if chosen in others else (others[0] if others else None)


def two_methods(what: str):
    m, series, name = _here()
    other = other_method()
    if other is None:
        return None
    rows = s.rows_of(series)
    if what == "energy":
        return F.method_scatter(rows, m, other, what, s.energy_unit(m), s.energy_unit(other),
                                name, 0.6 * bins()["near"])
    unit = s.time_unit()
    return F.method_scatter(rows, m, other, what, unit, unit, name, 0)


def pulse_shape():
    m, series, name = _here()
    return F.pulse_shape(s.rows_of(series), s.energy_unit(), m, name, 0.7 * bins()["near"],
                         colors())


def multiplicity():
    m, series, name = _here()
    c = s.count(m, series)
    if c.bands.empty or not c.total["poisson"] > 0:
        return None
    return F.multiplicity(c, m, name)


def counts_by_method():
    _, series, name = _here()
    if len(s.methods()) < 2:
        return None
    rows = [{"method": m, **s.count(m, series).total} for m in s.methods()]
    return F.compare_counts(pd.DataFrame(rows), name)


def weighted_mean(values, errors) -> tuple[float, float, float, int]:
    v, e = np.asarray(values, float), np.asarray(errors, float)
    good = np.isfinite(v) & np.isfinite(e) & (e > 0)
    if not good.any():
        return np.nan, np.nan, np.nan, 0
    w = 1 / e[good] ** 2
    mean = float((w * v[good]).sum() / w.sum())
    chi2 = float((w * (v[good] - mean) ** 2).sum())
    return mean, float(w.sum() ** -0.5), chi2, int(good.sum()) - 1


def by_run():
    """Rate ratio of every run of one series."""
    m, series, name = _here()
    how = s.counting()
    r = s.result(m, series, each_run=True)
    if r.runs.empty:
        return None
    v, e = 1e3 * r.runs[f"{how}_ratio"], 1e3 * r.runs[f"{how}_ratio_sd"]
    return F.run_plot(r.runs["run"], v, e, *weighted_mean(v, e),
                      "Proton rate / (α + t) rate (10⁻³)", "Rate ratio for each run",
                      f"{name}, {METHOD_NAMES[m]}, {low_first(s.COUNTING[how])}", m)


SCANS = {"end": "End of the signal window", "start": "Start of the signal window",
         "cut": "Lowest energy"}


def scan_values(what: str, m: str, series: int) -> np.ndarray:
    """Positions to try, around the one in use."""
    g = s.gates(m, series)
    if what == "end":
        return np.arange(g.signal[0] + 60, min(g.signal[1] + 330, 1700), 20)
    if what == "start":
        return np.arange(max(0, g.signal[0] - 200), g.signal[1] - 40, 20)
    c = s.center(m, series)
    return np.linspace(0.1, 1.0, 37) * c if c else np.array([])


def stability(what: str):
    m, series, name = _here()
    how = s.counting()
    values = scan_values(what, m, series)
    if not len(values):
        return None
    g = s.gates(m, series)
    key = ("scan", s.data().token, m, series, what, g, tuple(s.used_runs(series)["run"]))
    table = s._cached(key, lambda: studies.window_scan(
        s.rows_of(series), s.used_runs(series), m, g, what, values))
    if table.empty:
        return None
    if what == "cut":
        unit = s.energy_unit()
        now = g.cut[0] if g.cut else g.bands[0][0]
        x, now, label = unit.show(table["value"]), unit.show(now), f"Lowest energy ({unit.short})"
    else:
        unit = s.time_unit()
        now = g.signal[0] if what == "start" else g.signal[1]
        x, now, label = unit.show(table["value"]), unit.show(now), f"{SCANS[what]} ({unit.short})"
    return F.scan_curve(table, x, now, label, how, f"Count against the {low_first(SCANS[what])}",
                        name, m)


def run_trends():
    m, series, name = _here()
    rows = s.rows_of(series)
    table = studies.run_trend(rows, s.count(m, series).marks, m)
    return F.run_trends(table, s.energy_unit(), s.time_unit(), m, name)


def peak_table() -> pd.DataFrame:
    m, series, _ = _here()
    found = s.peak(m, series)
    if found is None or not found.sigma > 0:
        return pd.DataFrame()
    return studies.fit_peaks(s.count(m, series).marks, s.gates(m, series), found.center,
                             found.sigma)


def peaks():
    m, series, name = _here()
    table = peak_table()
    if table.empty:
        return None
    return F.peak_fits(s.count(m, series).marks, s.gates(m, series), table, s.energy_unit(), m,
                       name, bins()["width"])


def pile(channel: str):
    """Waveforms on top of each other, from the files on this computer."""
    m, series, name = _here()
    runs = with_waveforms(s.used_runs(series))
    marks = s.count(m, series).marks
    chosen = s.get("pile_kind", "1")
    mask = {"all": np.ones(len(marks), bool), "1": marks["signal"] & (marks["band"] == 1),
            "2": marks["signal"] & (marks["band"] == 2),
            "background": marks["background"]}[chosen]
    rows = s.data().events.loc[marks.index[mask]]
    rows = rows[rows["run"].isin(runs["run"])]
    if rows.empty:
        return None
    key = ("pile", s.data().token, channel, series, m, chosen, s.gates(m, series), len(rows))
    made = s._cached(key, lambda: studies.pile_waveforms(rows, runs, channel))
    words = {"all": "every event", "1": "1 proton", "2": "2 protons",
             "background": "background window"}
    return F.waveform_pile(made, channel, s.time_unit(), f"{name}, {words[chosen]}", colors())


# --- Deep count -------------------------------------------------------------


def audit_table() -> pd.DataFrame:
    m, series, _ = _here()
    return deep.audit(s.count(m, series), s.gates(m, series), s.factor(m))


def records():
    m, _, name = _here()
    table = audit_table()
    return F.records(table, m, name) if table["records"].iloc[:-1].sum() else None


def variant_table() -> pd.DataFrame:
    """The count of the series on screen with one choice changed at a time."""
    m, series, _ = _here()
    g, runs = s.gates(m, series), s.used_runs(series)
    own, every, early = s.peak(m, series), s.peak(m), s.early(m)
    key = ("variants", s.data().token, m, series, g, early, s.factor(m), tuple(runs["run"]),
           tuple(runs["openings"]), s._runs_key(), s.get("bands:number", 4),
           s.get("bands:lowest", 0.3))
    fitted = own if own is not None and own.fitted else every
    return s._cached(key, lambda: deep.variants(
        s.rows_of(series), runs, m, g, early, s.center(m, series),
        every.center if every else None, fitted.sigma if fitted else None, s.factor(m),
        int(s.get("bands:number", 4)), float(s.get("bands:lowest", 0.3))))


def variant_changes():
    m, _, name = _here()
    how, table = s.counting(), variant_table()
    if len(table) < 2 or not table[how].iloc[0] > 0:
        return None
    return F.changes(table, how, s.COUNTING[how], m, name)


def same_number():
    m, series, name = _here()
    other = other_method()
    if other is None:
        return None
    table, percent = deep.agreement(s.count(m, series).marks, s.count(other, series).marks)
    return F.same_number(table, percent, m, other, name) if table.sum() else None


def outside():
    m, series, name = _here()
    return F.outside(s.count(m, series).marks, s.gates(m, series), s.early(m), s.energy_unit(), m,
                     name, bins()["wide"], is_log())


def outside_table() -> pd.DataFrame:
    m, series, _ = _here()
    rows = s.rows_of(series)
    rail = rows["preamp_rail" if m == TRAP else "spec_rail"]
    trap_ms = s.series_info().set_index("series").loc[series, "trap_ms"]
    return deep.outside_rates(s.count(m, series), rail, s.gates(m, series), s.early(m), trap_ms,
                              s.timing().proton_extra_us, s.settings().digitizer.sample_us)


def flag_table() -> pd.DataFrame:
    m, series, _ = _here()
    return deep.flags(s.rows_of(series), {k: s.count(k, series).marks for k in s.methods()}, m)


def second_look():
    m, _, name = _here()
    table = flag_table()
    return F.second_look(table, m, name) if table["records"].iloc[0] else None


# --- Neutrons ---------------------------------------------------------------


def monitor_series() -> int | None:
    return None if s.get("monitor_show", "all") == "all" else s.active_series()


def monitor_name() -> str:
    series = monitor_series()
    return "All series" if series is None else s.series_name(series)


def monitor_table() -> pd.DataFrame:
    return s.monitor(monitor_series())


def alpha_triton():
    table = monitor_table()
    if table.empty:
        return None
    return F.alpha_triton(table, {d: ratio_trend(table, d) for d in DETECTORS}, monitor_name())


def monitor_rate_table() -> pd.DataFrame:
    table = monitor_table()
    trap = s.series_info().set_index("series")["trap_ms"]
    seconds = np.array([
        s.timing().exposure(trap.get(a, np.nan), b)[1]
        for a, b in zip(table["series"], table["openings"], strict=True)], dtype=float)
    table["rate"] = table["monitor"] / seconds
    table["rate_sd"] = table["monitor_sd"] / seconds
    return table


def monitor_rates():
    table = monitor_rate_table()
    table = table[table["rate"].notna()]
    return None if table.empty else F.monitor_rates(table, monitor_name())


def monitor_regions():
    table = monitor_table()
    return None if table.empty else F.monitor_regions(table, monitor_name())


def monitor_pulls():
    table = monitor_table()
    return None if table["sigmas"].dropna().empty else F.monitor_pulls(table, monitor_name())


def neutron_ways():
    table = monitor_table()
    if table.empty:
        return None
    return F.neutron_ways(
        studies.neutron_totals(table, float(s.get("post_scale", 1.0))), monitor_name())


def history_runs() -> pd.DataFrame:
    """Runs of the series on screen whose neutron files are on this computer."""
    runs = s.used_runs(s.active_series())
    files = runs.assign(path=runs["neutron_path"].fillna(""))
    return with_waveforms(files)


def monitor_inside():
    runs = history_runs()
    if runs.empty:
        return None
    numbers = [int(v) for v in runs["run"]]
    run = s.get("history_run")
    run = run if run in numbers else numbers[0]
    history = read_counter_history(runs.set_index("run").loc[run, "path"])
    series = s.active_series()
    trap_ms = s.series_info().set_index("series").loc[series, "trap_ms"]
    if not trap_ms > 0:
        return None
    seconds = s.timing().exposure(trap_ms, 1)[1]
    return F.monitor_history(history, seconds, f"{s.series_name(series)}, run {run}")


def rates():
    """Proton rate against neutron rate."""
    if not s.has_protons():
        return None
    m, series, name = _here()
    trap_ms = s.series_info().set_index("series").loc[series, "trap_ms"]
    table = s.monitor(series)
    if table.empty or not trap_ms > 0:
        return None
    points = studies.run_rates(s.count(m, series), table, *s.timing().exposure(trap_ms, 1))
    points = points[points["proton_rate_sd"] > 0]
    if points.empty:
        return None
    # A line through zero is the ratio of the sums, weighted like the points.
    ratio = weighted_mean(points["proton_rate"] / points["neutron_rate"],
                          points["proton_rate_sd"] / points["neutron_rate"])[0]
    line = type("Line", (), {"slope": ratio})
    return F.rate_scatter(points, line, m, name)


# --- Lifetime ---------------------------------------------------------------


def lifetime_parts():
    m, how = s.method(), s.counting()
    life, used, why = s.fit(s.results(m), how)
    return life, used, why


def lifetime():
    m, how = s.method(), s.counting()
    life, used, _ = lifetime_parts()
    if not used:
        return None
    return F.lifetime_fit([r.length for r in used], [r.ratio[how][0] for r in used],
                          [r.ratio[how][1] for r in used], life, m, s.COUNTING[how],
                          [r.name for r in used])


def lifetimes():
    table = s.lifetime_table()
    if table.empty or table["lifetime"].isna().all():
        return None
    source = s.data().source
    return F.compare_lifetimes(table, source.get("lifetime_s") if source else None)


def leave_out_table() -> pd.DataFrame:
    how = s.counting()
    life, used, _ = lifetime_parts()
    if life is None:
        return pd.DataFrame()
    return studies.leave_one_out(
        [str(r.series) for r in used], [r.length for r in used], [r.ratio[how][0] for r in used],
        [r.ratio[how][1] for r in used], s.deposit())


def leave_out():
    table = leave_out_table()
    if table.empty:
        return None
    life = lifetime_parts()[0]
    return F.without_one(table, life.seconds, life.counting_sd, s.method(),
                         s.COUNTING[s.counting()])


def test_points() -> pd.DataFrame:
    """Rate ratio or lifetime against a trap setting."""
    m, how = s.method(), s.counting()
    source, what = s.get("test:x", "setting"), s.get("test:y", "ratio")
    rows = [r for r in s.results(m) if np.isfinite(getattr(r, source))]
    if what == "lifetime":
        groups: dict[float, list] = {}
        for r in rows:
            groups.setdefault(getattr(r, source), []).append(r)
        fits = {k: s.fit(v, how)[0] for k, v in groups.items()}
        points = [(k, v.seconds, v.sd, f"{len(groups[k])} series") for k, v in fits.items() if v]
    else:
        points = [(getattr(r, source), 1e3 * r.ratio[how][0], 1e3 * r.ratio[how][1], r.name)
                  for r in rows if np.isfinite(r.ratio[how][0])]
    return pd.DataFrame(points, columns=["x", "y", "sd", "name"]).sort_values("x")


def test_label() -> str:
    if s.get("test:x", "setting") == "setting":
        return s.get("test:name", "Mirror voltage (V)")
    return "Trapping time (ms)"


def systematic():
    points = test_points()
    if points.empty:
        return None
    low, high = float(points["x"].min()), float(points["x"].max())
    span = s.get("test:span") or (low, high)
    span = (max(low, span[0]), min(high, span[1]))
    inside = points[points["x"].between(*span)]
    line = fit_line(inside["x"], inside["y"], inside["sd"]) if inside["x"].nunique() > 1 else None
    y_label = ("Neutron lifetime (s)" if s.get("test:y") == "lifetime"
               else "Proton rate / (α + t) rate (10⁻³)")
    return F.against_setting(
        points["x"], points["y"], points["sd"], line, span, test_label(), y_label,
        f"Test of the {low_first(test_label().split(' (')[0])}", s.method(), list(points["name"]))


# --- The list ---------------------------------------------------------------


@dataclass(frozen=True)
class Plot:
    title: str
    group: str
    build: callable
    protons: bool = True
    neutrons: bool = False
    export: bool = True

    def ready(self) -> bool:
        """The loaded data can make this plot."""
        return (s.has_protons() or not self.protons) and (s.has_neutrons() or not self.neutrons)


P, N, L = "Protons", "Neutron monitor", "Neutron lifetime"
PLOTS: dict[str, Plot] = {
    "energy_time_map": Plot("Arrival time against energy", P, energy_time_map),
    "energy_time_surface": Plot("Energy and time as a surface", P, surface),
    "timing_spectrum": Plot("Arrival time spectrum", P, timing),
    "energy_spectrum": Plot("Energy spectrum", P, energy),
    "proton_counting": Plot("Counting protons in the energy spectrum", P, net),
    "protons_per_opening": Plot("Protons in one opening", P, multiplicity),
    "peak_fits": Plot("Fits to the proton peaks", P, peaks),
    "pulse_shape": Plot("Pulse shape against energy", P, pulse_shape),
    "three_methods": Plot("Energy spectra of the methods", P, three_methods),
    "energy_two_methods": Plot("Energy from two methods", P, lambda: two_methods("energy")),
    "time_two_methods": Plot("Time from two methods", P, lambda: two_methods("time")),
    "counts_by_method": Plot("Protons counted with each method", P, counts_by_method),
    "scan_window_end": Plot("Count against the window end", P, lambda: stability("end")),
    "scan_window_start": Plot("Count against the window start", P, lambda: stability("start")),
    "scan_energy_cut": Plot("Count against the lowest energy", P, lambda: stability("cut")),
    "run_trends": Plot("Stability from run to run", P, run_trends),
    "record_places": Plot("Where every record goes", P, records),
    "count_changes": Plot("Count with one choice changed", P, variant_changes),
    "second_look": Plot("Records that need a second look", P, second_look),
    "same_number": Plot("Protons from two methods", P, same_number),
    "outside_pulses": Plot("Pulses outside of the arrival peak", P, outside),
    "spec_amp_pile": Plot("Spec amp waveforms together", P, lambda: pile("spec"), export=False),
    "preamp_pile": Plot("Preamp waveforms together", P, lambda: pile("preamp"), export=False),
    "alpha_triton": Plot("Alpha to triton ratio", N, alpha_triton, False, True),
    "monitor_rates": Plot("Neutron monitor rate", N, monitor_rates, False, True),
    "monitor_regions": Plot("Counts between the thresholds", N, monitor_regions, False, True),
    "monitor_pulls": Plot("Alphas minus tritons", N, monitor_pulls, False, True),
    "neutron_ways": Plot("Three ways to count the neutrons", N, neutron_ways, False, True),
    "monitor_inside_run": Plot("Rate inside one run", N, monitor_inside, False, True, False),
    "proton_neutron_rates": Plot("Proton rate against neutron rate", N, rates, True, True),
    "proton_trap": Plot("The proton trap", L, proton_trap, False),
    "ratio_by_run": Plot("Rate ratio of each run", L, by_run, True, True),
    "spectra_by_length": Plot("Energy spectrum for each trap length", L, by_length, True, True),
    "lifetime_fit": Plot("Lifetime fit", L, lifetime, True, True),
    "lifetime_by_method": Plot("Lifetime with each method", L, lifetimes, True, True),
    "one_series_left_out": Plot("One series left out", L, leave_out, True, True),
    "systematic_test": Plot("Systematic test", L, systematic, True, True, False),
}


# --- Tables -----------------------------------------------------------------


WHOLE_TABLES = ("summary", "series", "lifetime")  # these hold every series


def table_names() -> dict[str, str]:
    """Tables that the loaded files can fill."""
    out = {"events": "Events"} if s.has_protons() else {}
    out["runs"] = "Runs"
    if s.has_neutrons():
        out["neutrons"] = "Neutron counts"
    out["summary"] = "Summary"
    out["series"] = "Every method"
    if s.has_protons() and s.has_neutrons():
        out["lifetime"] = "Lifetimes"
    return out


def table(kind: str, series: list[int]) -> pd.DataFrame:
    if kind == "events":
        parts = []
        for number in series:
            marks = tuple((m, s.factor(m), s.gates(m, number)) for m in s.methods())
            key = ("event_table", s.data().token, number, marks, s._runs_key(number))
            parts.append(s._cached(key, lambda number=number: s.event_table([number])))
        return pd.concat(parts, ignore_index=True)
    if kind == "runs":
        found = s.runs_table()
    elif kind == "neutrons":
        found = s.neutron_table()
    elif kind == "summary":
        return s.summary()
    elif kind == "series":
        return s.series_summary()
    else:
        return s.lifetime_table()
    return found[found["series"].isin(series)].reset_index(drop=True)
